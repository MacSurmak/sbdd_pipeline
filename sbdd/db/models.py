"""Clean v2 3NF SQLAlchemy 2.0 relational schema (SQLite WAL & PostgreSQL compatible)."""

from datetime import datetime, timezone
from typing import Final
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Table,
    Text,
    UniqueConstraint,
    event,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.orm.attributes import Event

from sbdd.domain.errors import DatabaseError

FORBIDDEN_SCRATCH_TOKENS: Final[tuple[str, ...]] = (
    "/tmp/",
    "/var/tmp/",
    "slurm_tmp",
    "SLURM_TMPDIR",
    "/work/",
    ".nextflow",
    "..",
)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Declarative base for SBDD v2 3NF ORM models (dialect-agnostic SQLAlchemy 2.0)."""


library_substances: Final[Table] = Table(
    "library_substances",
    Base.metadata,
    Column(
        "library_id",
        Integer,
        ForeignKey("libraries.id", ondelete="CASCADE"),
        primary_key=True,
    ),
    Column(
        "substance_id",
        Integer,
        ForeignKey("substances.id", ondelete="CASCADE"),
        primary_key=True,
    ),
    Index("ix_lib_subs_sub", "substance_id", "library_id"),
)


class ConfigSnapshot(Base):
    """Immutable snapshot of a canonical Pydantic stage configuration keyed by param_hash."""

    __tablename__ = "config_snapshots"
    __table_args__ = (
        UniqueConstraint("stage", "engine", "param_hash", name="uq_config_snapshot"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    stage: Mapped[str] = mapped_column(String(32), nullable=False)
    engine: Mapped[str] = mapped_column(String(32), nullable=False)
    param_hash: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    canonical_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )


class Artifact(Base):
    """Authoritative registry of binary artifacts stored in ArtifactStore (NFS/S3)."""

    __tablename__ = "artifacts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    key: Mapped[str] = mapped_column(String(512), unique=True, index=True, nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )


class Target(Base):
    """Biological macromolecular target (e.g., GAT1, RyR2)."""

    __tablename__ = "targets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(128), unique=True, index=True, nullable=False)
    reference_sequence: Mapped[str | None] = mapped_column(Text, nullable=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    frames: Mapped[list["ReceptorFrame"]] = relationship(
        back_populates="target", cascade="all, delete-orphan"
    )
    md_systems: Mapped[list["MdSystem"]] = relationship(
        back_populates="target", cascade="all, delete-orphan"
    )


class ReceptorFrame(Base):
    """Specific 3D conformation of a Target (crystal, healed, NMR, MD medoid)."""

    __tablename__ = "receptor_frames"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    target_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("targets.id", ondelete="CASCADE"), nullable=False
    )
    name: Mapped[str] = mapped_column(String(128), unique=True, index=True, nullable=False)
    source_type: Mapped[str] = mapped_column(String(32), default="crystal", nullable=False)
    state: Mapped[str] = mapped_column(String(32), default="raw", nullable=False)
    parent_frame_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("receptor_frames.id", ondelete="SET NULL"), nullable=True
    )
    artifact_key: Mapped[str] = mapped_column(String(512), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    target: Mapped["Target"] = relationship(back_populates="frames")
    docking_poses: Mapped[list["DockingPose"]] = relationship(
        back_populates="receptor_frame", cascade="all, delete-orphan"
    )
    md_systems: Mapped[list["MdSystem"]] = relationship(
        back_populates="receptor_frame", cascade="all, delete-orphan"
    )


class Library(Base):
    """Named screening library linked Many-to-Many with deduplicated Substance records."""

    __tablename__ = "libraries"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(128), unique=True, index=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    substances: Mapped[list["Substance"]] = relationship(
        secondary=library_substances, back_populates="libraries"
    )


class Substance(Base):
    """Abstract 2D chemical substance deduplicated by neutral Standard InChIKey."""

    __tablename__ = "substances"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    inchikey: Mapped[str] = mapped_column(
        String(27), unique=True, index=True, nullable=False
    )
    smiles: Mapped[str] = mapped_column(Text, nullable=False)
    name: Mapped[str] = mapped_column(String(256), nullable=False)
    res_name: Mapped[str] = mapped_column(String(8), nullable=False)
    substance_type: Mapped[str] = mapped_column(
        String(32), default="ligand", nullable=False
    )
    state: Mapped[str] = mapped_column(String(32), default="raw", nullable=False)
    artifact_key: Mapped[str | None] = mapped_column(String(512), nullable=True)
    sdf_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    libraries: Mapped[list["Library"]] = relationship(
        secondary=library_substances, back_populates="substances"
    )
    states: Mapped[list["SubstanceState"]] = relationship(
        back_populates="substance", cascade="all, delete-orphan"
    )
    docking_poses: Mapped[list["DockingPose"]] = relationship(
        back_populates="substance", cascade="all, delete-orphan"
    )


class SubstanceState(Base):
    """Physical 3D microstate (protomer/tautomer/charge) keyed by deterministic state_hash."""

    __tablename__ = "substance_states"
    __table_args__ = (
        UniqueConstraint("substance_id", "state_hash", name="uq_substance_state_hash"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    substance_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("substances.id", ondelete="CASCADE"), nullable=False
    )
    state_hash: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    isomeric_smiles: Mapped[str] = mapped_column(Text, nullable=False)
    formal_charge: Mapped[int] = mapped_column(Integer, nullable=False)
    state: Mapped[str] = mapped_column(String(32), default="raw", nullable=False)
    forcefield: Mapped[str | None] = mapped_column(String(32), nullable=True)
    charge_method: Mapped[str | None] = mapped_column(String(32), nullable=True)
    sdf_artifact_key: Mapped[str | None] = mapped_column(String(512), nullable=True)
    mol2_artifact_key: Mapped[str | None] = mapped_column(String(512), nullable=True)
    frcmod_artifact_key: Mapped[str | None] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    substance: Mapped["Substance"] = relationship(back_populates="states")
    docking_poses: Mapped[list["DockingPose"]] = relationship(
        back_populates="substance_state", cascade="all, delete-orphan"
    )


class DockingRun(Base):
    """Analytical virtual screening or redocking campaign linked M2M to cached DockingPose."""

    __tablename__ = "docking_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(128), unique=True, index=True, nullable=False)
    mode: Mapped[str] = mapped_column(String(32), nullable=False)
    config_snapshot_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("config_snapshots.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    run_poses: Mapped[list["DockingRunPose"]] = relationship(
        back_populates="docking_run", cascade="all, delete-orphan"
    )


class DockingPose(Base):
    """Immutable 3D binding mode cached strictly by (frame, substance, engine, param_hash, mode)."""

    __tablename__ = "docking_poses"
    __table_args__ = (
        UniqueConstraint(
            "receptor_frame_id",
            "substance_id",
            "engine",
            "param_hash",
            "mode_index",
            name="uq_docking_pose_cache",
        ),
        Index(
            "ix_docking_pose_cache_cover",
            "receptor_frame_id",
            "engine",
            "param_hash",
            "substance_id",
            "mode_index",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    receptor_frame_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("receptor_frames.id", ondelete="CASCADE"), nullable=False
    )
    substance_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("substances.id", ondelete="CASCADE"), nullable=False
    )
    substance_state_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("substance_states.id", ondelete="CASCADE"), nullable=True
    )
    engine: Mapped[str] = mapped_column(String(32), nullable=False)
    param_hash: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    mode_index: Mapped[int] = mapped_column(Integer, nullable=False)
    vina_affinity: Mapped[float] = mapped_column(Float, nullable=False)
    insitu_rmsd: Mapped[float | None] = mapped_column(Float, nullable=True)
    artifact_key: Mapped[str] = mapped_column(String(512), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    receptor_frame: Mapped["ReceptorFrame"] = relationship(back_populates="docking_poses")
    substance: Mapped["Substance"] = relationship(back_populates="docking_poses")
    substance_state: Mapped["SubstanceState | None"] = relationship(
        back_populates="docking_poses"
    )
    run_links: Mapped[list["DockingRunPose"]] = relationship(
        back_populates="docking_pose", cascade="all, delete-orphan"
    )


class DockingRunPose(Base):
    """Many-to-Many link so deleting a DockingRun never destroys cached DockingPose rows."""

    __tablename__ = "docking_run_poses"
    __table_args__ = (Index("ix_drp_pose", "docking_pose_id", "docking_run_id"),)

    docking_run_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("docking_runs.id", ondelete="CASCADE"), primary_key=True
    )
    docking_pose_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("docking_poses.id", ondelete="CASCADE"), primary_key=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    docking_run: Mapped["DockingRun"] = relationship(back_populates="run_poses")
    docking_pose: Mapped["DockingPose"] = relationship(back_populates="run_links")


class MdSystem(Base):
    """Thermodynamic MD system (ReceptorFrame + optional ligand microstate + solvent/membrane)."""

    __tablename__ = "md_systems"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    target_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("targets.id", ondelete="CASCADE"), nullable=False
    )
    receptor_frame_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("receptor_frames.id", ondelete="CASCADE"), nullable=False
    )
    ligand_state_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("substance_states.id", ondelete="SET NULL"), nullable=True
    )
    config_snapshot_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("config_snapshots.id", ondelete="SET NULL"), nullable=True
    )
    name: Mapped[str] = mapped_column(String(128), unique=True, index=True, nullable=False)
    state: Mapped[str] = mapped_column(String(32), default="raw", nullable=False)
    membrane: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    gro_artifact_key: Mapped[str | None] = mapped_column(String(512), nullable=True)
    top_artifact_key: Mapped[str | None] = mapped_column(String(512), nullable=True)
    ndx_artifact_key: Mapped[str | None] = mapped_column(String(512), nullable=True)
    prmtop_artifact_key: Mapped[str | None] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    target: Mapped["Target"] = relationship(back_populates="md_systems")
    receptor_frame: Mapped["ReceptorFrame"] = relationship(back_populates="md_systems")
    restraints: Mapped[list["SystemRestraint"]] = relationship(
        back_populates="md_system", cascade="all, delete-orphan"
    )
    chunks: Mapped[list["TrajectoryChunk"]] = relationship(
        back_populates="md_system", cascade="all, delete-orphan"
    )
    mmpbsa_replicates: Mapped[list["MmpbsaReplicate"]] = relationship(
        back_populates="md_system", cascade="all, delete-orphan"
    )


class SystemRestraint(Base):
    """Dynamic equilibration position-restraint ladder step for an MdSystem."""

    __tablename__ = "system_restraints"
    __table_args__ = (
        UniqueConstraint("md_system_id", "step_order", name="uq_system_restraint_step"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    md_system_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("md_systems.id", ondelete="CASCADE"), nullable=False
    )
    step_order: Mapped[int] = mapped_column(Integer, nullable=False)
    force_constant_kj: Mapped[float] = mapped_column(Float, nullable=False)
    selection_group: Mapped[str] = mapped_column(String(64), nullable=False)
    duration_ps: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    md_system: Mapped["MdSystem"] = relationship(back_populates="restraints")


class TrajectoryChunk(Base):
    """Dynamic MD production chunk (1..N without static Nextflow ceiling)."""

    __tablename__ = "trajectory_chunks"
    __table_args__ = (
        UniqueConstraint(
            "md_system_id",
            "replicate",
            "chunk_index",
            name="uq_md_system_rep_chunk",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    md_system_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("md_systems.id", ondelete="CASCADE"), nullable=False
    )
    replicate: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    start_ns: Mapped[float] = mapped_column(Float, nullable=False)
    end_ns: Mapped[float] = mapped_column(Float, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="pending", nullable=False)
    slurm_job_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    tpr_artifact_key: Mapped[str | None] = mapped_column(String(512), nullable=True)
    xtc_artifact_key: Mapped[str | None] = mapped_column(String(512), nullable=True)
    cpt_artifact_key: Mapped[str | None] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    md_system: Mapped["MdSystem"] = relationship(back_populates="chunks")


class MmpbsaReplicate(Base):
    """Per-replicate MM-PBSA / MM-GBSA thermodynamic binding free energy record."""

    __tablename__ = "mmpbsa_replicates"
    __table_args__ = (
        UniqueConstraint(
            "md_system_id",
            "replicate",
            "config_snapshot_id",
            name="uq_mmpbsa_system_rep_cfg",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    md_system_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("md_systems.id", ondelete="CASCADE"), nullable=False
    )
    replicate: Mapped[int] = mapped_column(Integer, nullable=False)
    config_snapshot_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("config_snapshots.id", ondelete="RESTRICT"), nullable=False
    )
    delta_g_mean: Mapped[float] = mapped_column(Float, nullable=False)
    delta_g_sem: Mapped[float] = mapped_column(Float, nullable=False)
    csv_artifact_key: Mapped[str] = mapped_column(String(512), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    md_system: Mapped["MdSystem"] = relationship(back_populates="mmpbsa_replicates")


def _validate_non_scratch_key(
    target: Base,
    value: str | None,
    _oldvalue: str | None,
    initiator: Event,
) -> None:
    """ORM barrier rejecting ephemeral scratch or traversal paths in artifact key columns."""
    if not value:
        return
    val_str = str(value)
    for token in FORBIDDEN_SCRATCH_TOKENS:
        if token in val_str:
            col_name = initiator.key if hasattr(initiator, "key") else "artifact_key"
            cls_name = target.__class__.__name__
            raise DatabaseError(
                f"Scratch or traversal path rejected in {cls_name}.{col_name}: {val_str!r}"
            )


for _artifact_col in (
    Artifact.key,
    ReceptorFrame.artifact_key,
    Substance.artifact_key,
    SubstanceState.sdf_artifact_key,
    SubstanceState.mol2_artifact_key,
    SubstanceState.frcmod_artifact_key,
    DockingPose.artifact_key,
    MdSystem.gro_artifact_key,
    MdSystem.top_artifact_key,
    MdSystem.ndx_artifact_key,
    MdSystem.prmtop_artifact_key,
    TrajectoryChunk.tpr_artifact_key,
    TrajectoryChunk.xtc_artifact_key,
    TrajectoryChunk.cpt_artifact_key,
    MmpbsaReplicate.csv_artifact_key,
):
    event.listen(_artifact_col, "set", _validate_non_scratch_key)
