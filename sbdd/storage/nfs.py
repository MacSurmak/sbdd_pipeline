"""Atomic, crash-safe NFS/POSIX implementation of ArtifactStore."""

import hashlib
import os
from pathlib import Path
import uuid

from sbdd.domain.errors import ArtifactIntegrityError, StorageError
from sbdd.storage.protocol import (
    SHA256_CHUNK_BYTES,
    ArtifactRef,
    ArtifactStore,
    compute_file_sha256,
    validate_artifact_key,
)


def _atomic_copy_stream(src: Path, dst: Path) -> tuple[str, int]:
    """Copies `src` to `dst` via sibling temp file + fsync + os.replace, returning (sha256, size)."""
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
    except PermissionError as exc:
        raise StorageError(
            f"Permission denied creating NFS ArtifactStore directory {dst.parent} "
            f"(uid={os.getuid()}): {exc}"
        ) from exc
    tmp_path = dst.with_name(f".tmp.{dst.name}.{os.getpid()}.{uuid.uuid4().hex}")
    digest = hashlib.sha256()
    total_bytes = 0
    try:
        with src.open("rb") as src_f, tmp_path.open("wb") as dst_f:
            while True:
                chunk = src_f.read(SHA256_CHUNK_BYTES)
                if not chunk:
                    break
                dst_f.write(chunk)
                digest.update(chunk)
                total_bytes += len(chunk)
            dst_f.flush()
            os.fsync(dst_f.fileno())
        os.replace(tmp_path, dst)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return digest.hexdigest(), total_bytes


def _atomic_write_bytes(payload: bytes, dst: Path) -> tuple[str, int]:
    """Writes raw bytes to `dst` via sibling temp file + fsync + os.replace."""
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
    except PermissionError as exc:
        raise StorageError(
            f"Permission denied creating NFS ArtifactStore directory {dst.parent} "
            f"(uid={os.getuid()}): {exc}"
        ) from exc
    tmp_path = dst.with_name(f".tmp.{dst.name}.{os.getpid()}.{uuid.uuid4().hex}")
    digest = hashlib.sha256(payload).hexdigest()
    try:
        with tmp_path.open("wb") as dst_f:
            dst_f.write(payload)
            dst_f.flush()
            os.fsync(dst_f.fileno())
        os.replace(tmp_path, dst)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return digest, len(payload)


class NfsArtifactStore(ArtifactStore):
    """POSIX/NFS ArtifactStore with atomic staging, idempotent dedup, and SHA-256 verification."""

    def __init__(self, root_dir: Path) -> None:
        if not root_dir.is_absolute():
            raise StorageError(f"NfsArtifactStore root_dir must be absolute: {root_dir}")
        self._root = root_dir.resolve()
        if not self._root.exists():
            raise StorageError(
                f"NFS ArtifactStore root does not exist: {self._root}. "
                "Verify NFS mount and cluster provisioning."
            )
        if not self._root.is_dir():
            raise StorageError(f"NFS ArtifactStore root is not a directory: {self._root}")
        if not os.access(self._root, os.R_OK | os.W_OK | os.X_OK):
            raise StorageError(
                f"NFS ArtifactStore root is not writable by uid={os.getuid()}: {self._root}"
            )

    @property
    def root_dir(self) -> Path:
        """Returns the resolved absolute root directory of this store."""
        return self._root

    def _resolve_key(self, key: str) -> tuple[str, Path]:
        clean_key = validate_artifact_key(key)
        target = (self._root / clean_key).resolve()
        if not target.is_relative_to(self._root) or target == self._root:
            raise StorageError(f"Artifact key escapes store root: {key!r}")
        return clean_key, target

    def put_file(
        self, key: str, source_path: Path, *, overwrite: bool = False
    ) -> ArtifactRef:
        """Atomically publishes a local file into the store (idempotent on identical SHA-256)."""
        clean_key, target = self._resolve_key(key)
        resolved_src = source_path.resolve()
        if not resolved_src.exists() or not resolved_src.is_file():
            raise StorageError(f"Source file does not exist or is not a file: {resolved_src}")

        if target.exists() and not overwrite:
            src_hash, src_size = compute_file_sha256(resolved_src)
            dst_hash, dst_size = compute_file_sha256(target)
            if src_hash == dst_hash and src_size == dst_size:
                return ArtifactRef(key=clean_key, sha256=dst_hash, size_bytes=dst_size)
            raise StorageError(
                f"Artifact '{clean_key}' already exists with different content "
                f"(existing={dst_hash[:12]}, incoming={src_hash[:12]}); pass overwrite=True to replace"
            )

        sha256_hex, size_bytes = _atomic_copy_stream(resolved_src, target)
        return ArtifactRef(key=clean_key, sha256=sha256_hex, size_bytes=size_bytes)

    def put_bytes(
        self, key: str, payload: bytes, *, overwrite: bool = False
    ) -> ArtifactRef:
        """Atomically publishes raw bytes into the store (idempotent on identical SHA-256)."""
        clean_key, target = self._resolve_key(key)
        incoming_hash = hashlib.sha256(payload).hexdigest()

        if target.exists() and not overwrite:
            dst_hash, dst_size = compute_file_sha256(target)
            if incoming_hash == dst_hash and len(payload) == dst_size:
                return ArtifactRef(key=clean_key, sha256=dst_hash, size_bytes=dst_size)
            raise StorageError(
                f"Artifact '{clean_key}' already exists with different content "
                f"(existing={dst_hash[:12]}, incoming={incoming_hash[:12]}); pass overwrite=True to replace"
            )

        sha256_hex, size_bytes = _atomic_write_bytes(payload, target)
        return ArtifactRef(key=clean_key, sha256=sha256_hex, size_bytes=size_bytes)

    def get_file(
        self, key: str, dest_path: Path, *, expected_sha256: str | None = None
    ) -> ArtifactRef:
        """Atomically stages an artifact to `dest_path`, verifying SHA-256 if provided."""
        clean_key, target = self._resolve_key(key)
        if not target.exists() or not target.is_file():
            raise StorageError(f"Artifact not found in store: '{clean_key}'")

        resolved_dest = dest_path.expanduser().resolve()
        tmp_dest = resolved_dest.with_name(
            f".tmp.{resolved_dest.name}.{os.getpid()}.{uuid.uuid4().hex}"
        )
        resolved_dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            sha256_hex, size_bytes = _atomic_copy_stream(target, tmp_dest)
            if expected_sha256 is not None and sha256_hex != expected_sha256.lower():
                raise ArtifactIntegrityError(
                    f"SHA-256 mismatch for artifact '{clean_key}': "
                    f"expected={expected_sha256.lower()}, actual={sha256_hex}"
                )
            os.replace(tmp_dest, resolved_dest)
        except BaseException:
            if tmp_dest.exists():
                tmp_dest.unlink()
            raise
        return ArtifactRef(key=clean_key, sha256=sha256_hex, size_bytes=size_bytes)

    def read_bytes(
        self, key: str, *, expected_sha256: str | None = None
    ) -> bytes:
        """Reads artifact bytes directly, verifying SHA-256 if provided."""
        clean_key, target = self._resolve_key(key)
        if not target.exists() or not target.is_file():
            raise StorageError(f"Artifact not found in store: '{clean_key}'")

        data = target.read_bytes()
        if expected_sha256 is not None:
            actual = hashlib.sha256(data).hexdigest()
            if actual != expected_sha256.lower():
                raise ArtifactIntegrityError(
                    f"SHA-256 mismatch for artifact '{clean_key}': "
                    f"expected={expected_sha256.lower()}, actual={actual}"
                )
        return data

    def exists(self, key: str) -> bool:
        """Returns True if an artifact file exists at `key`."""
        _clean_key, target = self._resolve_key(key)
        return target.exists() and target.is_file()

    def stat(self, key: str) -> ArtifactRef:
        """Returns ArtifactRef (key, sha256, size_bytes) for an existing artifact."""
        clean_key, target = self._resolve_key(key)
        if not target.exists() or not target.is_file():
            raise StorageError(f"Artifact not found in store: '{clean_key}'")
        sha256_hex, size_bytes = compute_file_sha256(target)
        return ArtifactRef(key=clean_key, sha256=sha256_hex, size_bytes=size_bytes)

    def delete(self, key: str) -> bool:
        """Deletes artifact at `key`. Returns True if removed, False if already absent."""
        _clean_key, target = self._resolve_key(key)
        if not target.exists():
            return False
        if not target.is_file():
            raise StorageError(f"Cannot delete non-file path for key '{key}'")
        target.unlink()
        return True

    def list_keys(self, *, prefix: str = "") -> list[str]:
        """Returns sorted relative POSIX artifact keys matching `prefix`, ignoring temp staging files."""
        clean_prefix = prefix.strip()
        if clean_prefix:
            normalized_prefix = clean_prefix.rstrip("/")
            validate_artifact_key(normalized_prefix)
        else:
            normalized_prefix = ""

        keys: list[str] = []
        for dirpath, _dirnames, filenames in os.walk(self._root):
            dir_path = Path(dirpath)
            for fname in filenames:
                if fname.startswith(".tmp."):
                    continue
                rel = (dir_path / fname).relative_to(self._root).as_posix()
                if not normalized_prefix or rel == normalized_prefix or rel.startswith(f"{normalized_prefix}/"):
                    keys.append(rel)
        keys.sort()
        return keys
