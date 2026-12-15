"""Single ArtifactStore abstraction (NfsArtifactStore today, S3ArtifactStore/RustFS tomorrow)."""

from sbdd.storage.nfs import NfsArtifactStore
from sbdd.storage.protocol import (
    ArtifactRef,
    ArtifactStore,
    compute_file_sha256,
    validate_artifact_key,
)

__all__ = [
    "ArtifactRef",
    "ArtifactStore",
    "NfsArtifactStore",
    "compute_file_sha256",
    "validate_artifact_key",
]
