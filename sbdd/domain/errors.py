"""Typed domain exception hierarchy for fail-fast scientific validation."""


class SbddError(Exception):
    """Base exception for all SBDD v2 domain and platform errors."""


class DomainValidationError(SbddError):
    """Raised when a chemical, geometric, or physical invariant is violated."""


class ChemistryError(DomainValidationError):
    """Raised when molecular parsing, stereochemistry, or identity fails."""


class GeometryError(DomainValidationError):
    """Raised when 3D coordinate or bounding-box geometry is invalid."""


class ConfigurationError(SbddError):
    """Raised when pipeline or project configuration is missing, malformed, or invalid."""


class StorageError(SbddError):
    """Raised when artifact storage operations or key invariants fail."""


class ArtifactIntegrityError(StorageError):
    """Raised when a retrieved artifact fails SHA-256 integrity verification."""


class DatabaseError(SbddError):
    """Raised when relational integrity, scratch guards, or DB operations fail."""
