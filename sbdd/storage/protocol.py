"""Backend-agnostic ArtifactStore protocol, key validation, and streaming SHA-256."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
from typing import Final

from sbdd.domain.errors import StorageError

SHA256_CHUNK_BYTES: Final[int] = 65536
VALID_KEY_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9._/-]+$")


@dataclass(frozen=True, slots=True)
class ArtifactRef:
    """Immutable metadata descriptor for a stored binary artifact."""

    key: str
    sha256: str
    size_bytes: int


def validate_artifact_key(key: str) -> str:
    """
    Validates and normalizes a relative POSIX artifact key shared across NFS and S3.
    Strictly rejects empty keys, leading/trailing slashes, backslashes, '..' traversal,
    empty path segments, and unsafe characters.
    """
    if not key or key != key.strip():
        raise StorageError(f"Artifact key must be non-empty without outer whitespace: {key!r}")
    if "\\" in key or "\x00" in key:
        raise StorageError(f"Artifact key contains forbidden path characters: {key!r}")
    if key.startswith("/") or key.endswith("/"):
        raise StorageError(f"Artifact key must be relative without leading/trailing '/': {key!r}")
    if not VALID_KEY_PATTERN.match(key):
        raise StorageError(f"Artifact key contains unsupported characters: {key!r}")

    segments = key.split("/")
    for seg in segments:
        if not seg or seg in (".", ".."):
            raise StorageError(f"Artifact key contains invalid segment '{seg}': {key!r}")
        if seg.startswith(".tmp."):
            raise StorageError(f"Artifact key cannot use reserved staging prefix '.tmp.': {key!r}")
    return key


def compute_file_sha256(path: Path) -> tuple[str, int]:
    """Computes (sha256_hex, size_bytes) in O(1) memory via 64 KiB streaming chunks."""
    resolved = path.resolve()
    if not resolved.exists() or not resolved.is_file():
        raise StorageError(f"Cannot hash missing or non-file path: {resolved}")

    digest = hashlib.sha256()
    total_bytes = 0
    with resolved.open("rb") as fh:
        while True:
            chunk = fh.read(SHA256_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
            total_bytes += len(chunk)
    return digest.hexdigest(), total_bytes


class ArtifactStore(ABC):
    """Single storage contract for all binary pipeline artifacts (NFS today, S3/RustFS tomorrow)."""

    @abstractmethod
    def put_file(
        self, key: str, source_path: Path, *, overwrite: bool = False
    ) -> ArtifactRef:
        """Atomically stores a local file under `key` and returns its verified ArtifactRef."""

    @abstractmethod
    def put_bytes(
        self, key: str, payload: bytes, *, overwrite: bool = False
    ) -> ArtifactRef:
        """Atomically stores raw bytes under `key` and returns its verified ArtifactRef."""

    @abstractmethod
    def get_file(
        self, key: str, dest_path: Path, *, expected_sha256: str | None = None
    ) -> ArtifactRef:
        """Atomically stages `key` to `dest_path`, verifying SHA-256 if provided."""

    @abstractmethod
    def read_bytes(
        self, key: str, *, expected_sha256: str | None = None
    ) -> bytes:
        """Reads artifact bytes directly, verifying SHA-256 if provided."""

    @abstractmethod
    def exists(self, key: str) -> bool:
        """Returns True if an artifact exists at `key`."""

    @abstractmethod
    def stat(self, key: str) -> ArtifactRef:
        """Returns ArtifactRef (key, sha256, size_bytes) for an existing artifact."""

    @abstractmethod
    def delete(self, key: str) -> bool:
        """Deletes artifact at `key`. Returns True if removed, False if already absent."""

    @abstractmethod
    def list_keys(self, *, prefix: str = "") -> list[str]:
        """Returns sorted relative POSIX artifact keys matching `prefix`."""
