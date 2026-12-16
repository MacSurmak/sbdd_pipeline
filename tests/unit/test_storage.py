"""Comprehensive invariant, security, atomicity, and integrity tests for sbdd.storage."""

import hashlib
import os
from pathlib import Path
from typing import Final
import pytest

from sbdd.domain.errors import ArtifactIntegrityError, StorageError
from sbdd.storage import (
    ArtifactRef,
    ArtifactStore,
    NfsArtifactStore,
    compute_file_sha256,
    validate_artifact_key,
)

# Larger than 64 KiB SHA256_CHUNK_BYTES to exercise multi-chunk streaming path
MULTI_CHUNK_PAYLOAD: Final[bytes] = b"SBDD_TRAJECTORY_FRAME_DATA_" * 6000
EXPECTED_MULTI_CHUNK_SIZE: Final[int] = len(MULTI_CHUNK_PAYLOAD)
EXPECTED_MULTI_CHUNK_SHA256: Final[str] = hashlib.sha256(MULTI_CHUNK_PAYLOAD).hexdigest()


# ---------------------------------------------------------------------------
# 1. Key validation & path-traversal security contracts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "valid_key",
    [
        "substances/ab/ABCDEF123456/lig.sdf",
        "docking/GAT1/unidock_abc123/poses.sdf",
        "md/sys_01/chunk_0001.xtc",
        "task_result.json",
    ],
)
def test_validate_artifact_key_accepts_valid_posix_keys(valid_key: str) -> None:
    assert validate_artifact_key(valid_key) == valid_key


@pytest.mark.parametrize(
    "bad_key",
    [
        "",
        "   ",
        " leading_space.sdf",
        "/etc/passwd",
        "substances/ab/",
        "substances//lig.sdf",
        "../escape.sdf",
        "substances/../../etc/passwd",
        "substances/./lig.sdf",
        "substances\\lig.sdf",
        "substances/bad\x00name.sdf",
        "substances/space in name.sdf",
        "substances/.tmp.reserved",
    ],
)
def test_validate_artifact_key_rejects_traversal_and_unsafe_keys(bad_key: str) -> None:
    with pytest.raises(StorageError):
        validate_artifact_key(bad_key)


# ---------------------------------------------------------------------------
# 2. Multi-chunk streaming put_file / get_file roundtrip & zero temp leftovers
# ---------------------------------------------------------------------------


def test_nfs_put_get_multi_chunk_roundtrip_and_zero_tmp_leftovers(
    tmp_path: Path,
) -> None:
    (tmp_path / "store").mkdir(exist_ok=True)
    store = NfsArtifactStore(tmp_path / "store")
    assert isinstance(store, ArtifactStore)

    src = tmp_path / "work" / "chunk_0001.xtc"
    src.parent.mkdir(parents=True)
    src.write_bytes(MULTI_CHUNK_PAYLOAD)

    ref = store.put_file("md/GAT1/chunk_0001.xtc", src)
    assert ref == ArtifactRef(
        key="md/GAT1/chunk_0001.xtc",
        sha256=EXPECTED_MULTI_CHUNK_SHA256,
        size_bytes=EXPECTED_MULTI_CHUNK_SIZE,
    )
    assert store.exists("md/GAT1/chunk_0001.xtc") is True
    assert store.stat("md/GAT1/chunk_0001.xtc") == ref

    # Verify zero leftover .tmp.* files in store
    tmp_leftovers = list(store.root_dir.rglob(".tmp.*"))
    assert tmp_leftovers == []

    # Stage-in to simulated $SLURM_TMPDIR/in/ with SHA-256 verification
    staged_dest = tmp_path / "slurm_tmpdir" / "in" / "chunk_0001.xtc"
    staged_ref = store.get_file(
        "md/GAT1/chunk_0001.xtc",
        staged_dest,
        expected_sha256=EXPECTED_MULTI_CHUNK_SHA256,
    )
    assert staged_ref == ref
    assert staged_dest.read_bytes() == MULTI_CHUNK_PAYLOAD
    assert compute_file_sha256(staged_dest) == (
        EXPECTED_MULTI_CHUNK_SHA256,
        EXPECTED_MULTI_CHUNK_SIZE,
    )


# ---------------------------------------------------------------------------
# 3. Crash-safety: temp file cleanup on mid-write / mid-copy I/O failure
# ---------------------------------------------------------------------------


def test_nfs_cleans_up_tmp_file_on_write_and_copy_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "store").mkdir(exist_ok=True)
    store = NfsArtifactStore(tmp_path / "store")
    src = tmp_path / "src.sdf"
    src.write_bytes(b"VALID_SDF_BYTES")

    def _fail_fsync(_fd: int) -> None:
        raise OSError("simulated disk full during fsync")

    monkeypatch.setattr(os, "fsync", _fail_fsync)

    with pytest.raises(OSError, match="simulated disk full"):
        store.put_bytes("docking/GAT1/fail_bytes.sdf", b"PAYLOAD")
    assert not store.exists("docking/GAT1/fail_bytes.sdf")
    assert list(store.root_dir.rglob(".tmp.*")) == []

    with pytest.raises(OSError, match="simulated disk full"):
        store.put_file("docking/GAT1/fail_file.sdf", src)
    assert not store.exists("docking/GAT1/fail_file.sdf")
    assert list(store.root_dir.rglob(".tmp.*")) == []


# ---------------------------------------------------------------------------
# 4. Idempotent deduplication vs conflict rejection vs explicit overwrite
# ---------------------------------------------------------------------------


def test_nfs_idempotent_dedup_conflict_rejection_and_overwrite(tmp_path: Path) -> None:
    (tmp_path / "store").mkdir(exist_ok=True)
    store = NfsArtifactStore(tmp_path / "store")
    key = "substances/ab/lig.sdf"
    payload_v1 = b"MOL_V1_COORDS"
    payload_v2 = b"MOL_V2_DIFFERENT_COORDS"

    ref1 = store.put_bytes(key, payload_v1)
    ref1_repeat = store.put_bytes(key, payload_v1)
    assert ref1_repeat == ref1

    src_same = tmp_path / "same.sdf"
    src_same.write_bytes(payload_v1)
    assert store.put_file(key, src_same) == ref1

    with pytest.raises(StorageError, match="already exists with different content"):
        store.put_bytes(key, payload_v2)

    src_diff = tmp_path / "diff.sdf"
    src_diff.write_bytes(payload_v2)
    with pytest.raises(StorageError, match="already exists with different content"):
        store.put_file(key, src_diff)

    ref2 = store.put_file(key, src_diff, overwrite=True)
    assert ref2.sha256 == hashlib.sha256(payload_v2).hexdigest()
    assert store.read_bytes(key) == payload_v2


# ---------------------------------------------------------------------------
# 5. Integrity verification (detects silent bitrot / corruption on NFS)
# ---------------------------------------------------------------------------


def test_nfs_detects_bitrot_and_leaves_no_corrupted_dest(tmp_path: Path) -> None:
    (tmp_path / "store").mkdir(exist_ok=True)
    store = NfsArtifactStore(tmp_path / "store")
    key = "docking/GAT1/pose.sdf"
    ref = store.put_bytes(key, b"ORIGINAL_VALID_SDF")

    stored_path = store.root_dir / key
    stored_path.write_bytes(b"CORRUPTED_BITROT_SDF")

    dest = tmp_path / "slurm_tmpdir" / "pose.sdf"
    with pytest.raises(ArtifactIntegrityError, match="SHA-256 mismatch"):
        store.get_file(key, dest, expected_sha256=ref.sha256)
    assert not dest.exists()
    assert list(dest.parent.glob(".tmp.*")) == []

    with pytest.raises(ArtifactIntegrityError, match="SHA-256 mismatch"):
        store.read_bytes(key, expected_sha256=ref.sha256)


# ---------------------------------------------------------------------------
# 6. Listing, prefix filtering, temp exclusion, delete idempotency & fail-fast
# ---------------------------------------------------------------------------


def test_nfs_list_keys_prefix_filtering_and_delete(tmp_path: Path) -> None:
    (tmp_path / "store").mkdir(exist_ok=True)
    store = NfsArtifactStore(tmp_path / "store")
    store.put_bytes("docking/GAT1/a.sdf", b"A")
    store.put_bytes("docking/GAT1/b.sdf", b"B")
    store.put_bytes("docking/GAT10/c.sdf", b"C")
    store.put_bytes("md/GAT1/traj.xtc", b"T")

    orphan_tmp = store.root_dir / "docking" / "GAT1" / ".tmp.orphan.123"
    orphan_tmp.write_bytes(b"PARTIAL")

    assert store.list_keys() == [
        "docking/GAT1/a.sdf",
        "docking/GAT1/b.sdf",
        "docking/GAT10/c.sdf",
        "md/GAT1/traj.xtc",
    ]
    assert store.list_keys(prefix="docking/GAT1") == [
        "docking/GAT1/a.sdf",
        "docking/GAT1/b.sdf",
    ]

    assert store.delete("docking/GAT1/a.sdf") is True
    assert store.delete("docking/GAT1/a.sdf") is False
    assert store.exists("docking/GAT1/a.sdf") is False


def test_nfs_fail_fast_on_relative_root_and_missing_artifacts(tmp_path: Path) -> None:
    with pytest.raises(StorageError, match="must be absolute"):
        NfsArtifactStore(Path("relative/store"))

    (tmp_path / "store").mkdir(exist_ok=True)
    store = NfsArtifactStore(tmp_path / "store")
    with pytest.raises(StorageError, match="Source file does not exist"):
        store.put_file("a/b.sdf", tmp_path / "missing.sdf")
    with pytest.raises(StorageError, match="Artifact not found"):
        store.get_file("a/missing.sdf", tmp_path / "out.sdf")
    with pytest.raises(StorageError, match="Artifact not found"):
        store.read_bytes("a/missing.sdf")
    with pytest.raises(StorageError, match="Artifact not found"):
        store.stat("a/missing.sdf")


def test_nfs_fail_fast_on_missing_or_readonly_root(tmp_path: Path) -> None:
    missing_root = tmp_path / "missing_nfs_root"
    with pytest.raises(StorageError, match="does not exist"):
        NfsArtifactStore(missing_root)
    assert not missing_root.exists()

    ro_root = tmp_path / "readonly_nfs_root"
    ro_root.mkdir()
    ro_root.chmod(0o555)
    try:
        with pytest.raises(StorageError, match="not writable"):
            NfsArtifactStore(ro_root)
    finally:
        ro_root.chmod(0o755)
