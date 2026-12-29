"""Clean v2 3NF SQLAlchemy 2.0 relational schema (SQLite WAL & PostgreSQL compatible)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Final, Literal, TypeAlias

from sqlalchemy import (
    Boolean,
    CheckConstraint,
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

from sbdd.db.admet_schema import AdmetAiColumnsMixin
from sbdd.domain.errors import DatabaseError

TrajectoryChunkStatus: TypeAlias = Literal["pending", "completed", "failed"]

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
    return datetime.now(UTC)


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


md_system_cofactors: Final[Table] = Table(
    "md_system_cofactors",
    Base.metadata,
    Column(
        "md_system_id",
        Integer,
        ForeignKey("md_systems.id", ondelete="CASCADE"),
        primary_key=True,
    ),
    Column(
        "structural_pose_id",
        Integer,
        ForeignKey("structural_poses.id", ondelete="CASCADE"),
        primary_key=True,
    ),
    Index("ix_md_system_cofactor_pose", "structural_pose_id"),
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
    membrane_preset: Mapped[str | None] = mapped_column(String(128), nullable=True)
    membrane_chains: Mapped[str | None] = mapped_column(String(128), nullable=True)
    membrane_topo: Mapped[str | None] = mapped_column(String(16), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    frames: Mapped[list[ReceptorFrame]] = relationship(
        back_populates="target", cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise",
    )
    md_systems: Mapped[list[MdSystem]] = relationship(
        back_populates="target", cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise",
    )


class ReceptorFrame(Base):
    """Specific 3D conformation of a Target (crystal, healed, NMR, MD medoid)."""

    __tablename__ = "receptor_frames"
    __table_args__ = (Index("ix_receptor_frame_target", "target_id"),)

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
    source_cluster_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("trajectory_clusters.id", ondelete="SET NULL"), nullable=True
    )
    artifact_key: Mapped[str] = mapped_column(
        String(512), ForeignKey("artifacts.key", ondelete="RESTRICT"), nullable=False
    )
    mae_artifact_key: Mapped[str | None] = mapped_column(
        String(512), ForeignKey("artifacts.key", ondelete="SET NULL"), nullable=True
    )
    membrane_preset: Mapped[str | None] = mapped_column(String(128), nullable=True)
    membrane_chains: Mapped[str | None] = mapped_column(String(128), nullable=True)
    membrane_topo: Mapped[str | None] = mapped_column(String(16), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    target: Mapped[Target] = relationship(back_populates="frames", lazy="raise")
    structural_poses: Mapped[list[StructuralPose]] = relationship(
        back_populates="receptor_frame", cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise",
    )
    docking_poses: Mapped[list[DockingPose]] = relationship(
        back_populates="receptor_frame", cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise",
    )
    md_systems: Mapped[list[MdSystem]] = relationship(
        back_populates="receptor_frame", cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise",
    )


class Library(Base):
    """Named screening library linked Many-to-Many with deduplicated Substance records."""

    __tablename__ = "libraries"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(128), unique=True, index=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    substances: Mapped[list[Substance]] = relationship(
        secondary=library_substances, back_populates="libraries",
        passive_deletes=True,
        lazy="raise",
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
    artifact_key: Mapped[str | None] = mapped_column(
        String(512), ForeignKey("artifacts.key", ondelete="SET NULL"), nullable=True
    )
    sdf_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    libraries: Mapped[list[Library]] = relationship(
        secondary=library_substances, back_populates="substances",
        passive_deletes=True,
        lazy="raise",
    )
    states: Mapped[list[SubstanceState]] = relationship(
        back_populates="substance", cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise",
    )
    epik_runs: Mapped[list[EpikRun]] = relationship(
        back_populates="substance", cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise",
    )
    docking_poses: Mapped[list[DockingPose]] = relationship(
        back_populates="substance", cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise",
    )
    physchem_profiles: Mapped[list[SubstancePhyschem]] = relationship(
        back_populates="substance", cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise",
    )
    admet_profiles: Mapped[list[SubstanceAdmet]] = relationship(
        back_populates="substance", cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise",
    )


class SubstanceState(Base):
    """Physical 3D microstate (protomer/tautomer/charge) keyed by deterministic state_hash."""

    __tablename__ = "substance_states"
    __table_args__ = (
        UniqueConstraint("substance_id", "state_hash", name="uq_substance_state_hash"),
        Index("ix_substance_state_sub", "substance_id"),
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
    sdf_artifact_key: Mapped[str | None] = mapped_column(
        String(512), ForeignKey("artifacts.key", ondelete="SET NULL"), nullable=True
    )
    mae_artifact_key: Mapped[str | None] = mapped_column(
        String(512), ForeignKey("artifacts.key", ondelete="SET NULL"), nullable=True
    )
    mol2_artifact_key: Mapped[str | None] = mapped_column(
        String(512), ForeignKey("artifacts.key", ondelete="SET NULL"), nullable=True
    )
    frcmod_artifact_key: Mapped[str | None] = mapped_column(
        String(512), ForeignKey("artifacts.key", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    substance: Mapped[Substance] = relationship(back_populates="states", lazy="raise")
    epik_run_states: Mapped[list[EpikRunState]] = relationship(
        back_populates="substance_state", cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise",
    )
    structural_poses: Mapped[list[StructuralPose]] = relationship(
        back_populates="substance_state", cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise",
    )
    docking_poses: Mapped[list[DockingPose]] = relationship(
        back_populates="substance_state", cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise",
    )


class EpikRun(Base):
    """Deterministic pH protonation enumeration cache for a Substance."""

    __tablename__ = "epik_runs"
    __table_args__ = (
        UniqueConstraint(
            "substance_id",
            "target_ph",
            "ph_tolerance",
            "max_states",
            name="uq_epik_run_params",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    substance_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("substances.id", ondelete="CASCADE"), nullable=False
    )
    target_ph: Mapped[float] = mapped_column(Float, nullable=False)
    ph_tolerance: Mapped[float] = mapped_column(Float, nullable=False)
    max_states: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    substance: Mapped[Substance] = relationship(back_populates="epik_runs", lazy="raise")
    run_states: Mapped[list[EpikRunState]] = relationship(
        back_populates="epik_run", cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise",
    )


class EpikRunState(Base):
    """pH-dependent state penalty and Boltzmann population for a SubstanceState."""

    __tablename__ = "epik_run_states"
    __table_args__ = (
        UniqueConstraint("epik_run_id", "substance_state_id", name="uq_epik_run_state"),
        Index("ix_epik_run_state_ss", "substance_state_id", "id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    epik_run_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("epik_runs.id", ondelete="CASCADE"), nullable=False
    )
    substance_state_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("substance_states.id", ondelete="CASCADE"), nullable=False
    )
    state_penalty: Mapped[float] = mapped_column(Float, nullable=False)
    population_pct: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    epik_run: Mapped[EpikRun] = relationship(back_populates="run_states", lazy="raise")
    substance_state: Mapped[SubstanceState] = relationship(
        back_populates="epik_run_states",
        lazy="raise",
    )


class StructuralPose(Base):
    """Experimental/crystal/healed 3D pose of a ligand, cofactor, or ion in a ReceptorFrame."""

    __tablename__ = "structural_poses"
    __table_args__ = (
        Index("ix_structural_pose_frame", "receptor_frame_id"),
        Index("ix_structural_pose_state", "substance_state_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    substance_state_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("substance_states.id", ondelete="CASCADE"), nullable=False
    )
    receptor_frame_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("receptor_frames.id", ondelete="CASCADE"), nullable=False
    )
    name: Mapped[str] = mapped_column(String(128), unique=True, index=True, nullable=False)
    role: Mapped[str] = mapped_column(String(32), default="cofactor", nullable=False)
    res_name: Mapped[str] = mapped_column(String(8), nullable=False)
    chain_id: Mapped[str | None] = mapped_column(String(8), nullable=True)
    resnum: Mapped[int | None] = mapped_column(Integer, nullable=True)
    origin: Mapped[str] = mapped_column(String(32), default="crystal", nullable=False)
    state: Mapped[str] = mapped_column(String(32), default="raw", nullable=False)
    artifact_key: Mapped[str] = mapped_column(
        String(512), ForeignKey("artifacts.key", ondelete="RESTRICT"), nullable=False
    )
    mae_artifact_key: Mapped[str | None] = mapped_column(
        String(512), ForeignKey("artifacts.key", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    substance_state: Mapped[SubstanceState] = relationship(
        back_populates="structural_poses",
        lazy="raise",
    )
    receptor_frame: Mapped[ReceptorFrame] = relationship(
        back_populates="structural_poses",
        lazy="raise",
    )
    cofactor_systems: Mapped[list[MdSystem]] = relationship(
        secondary=md_system_cofactors, back_populates="cofactors",
        passive_deletes=True,
        lazy="raise",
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

    run_poses: Mapped[list[DockingRunPose]] = relationship(
        back_populates="docking_run", cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise",
    )


class DockingPose(Base):
    """Immutable 3D binding mode cached strictly by (frame, substance, engine, param_hash, mode)."""

    __tablename__ = "docking_poses"
    __table_args__ = (
        UniqueConstraint(
            "receptor_frame_id",
            "substance_id",
            "substance_state_id",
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
        Index("ix_docking_pose_sub", "substance_id"),
        Index("ix_docking_pose_state", "substance_state_id"),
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
    ligand_efficiency: Mapped[float | None] = mapped_column(Float, nullable=True)
    insitu_rmsd: Mapped[float | None] = mapped_column(Float, nullable=True)
    artifact_key: Mapped[str] = mapped_column(
        String(512), ForeignKey("artifacts.key", ondelete="RESTRICT"), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    receptor_frame: Mapped[ReceptorFrame] = relationship(back_populates="docking_poses", lazy="raise")
    substance: Mapped[Substance] = relationship(back_populates="docking_poses", lazy="raise")
    substance_state: Mapped[SubstanceState | None] = relationship(
        back_populates="docking_poses",
        lazy="raise",
    )
    run_links: Mapped[list[DockingRunPose]] = relationship(
        back_populates="docking_pose", cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise",
    )


class SubstancePhyschem(Base):
    """Deterministic 2D RDKit physicochemical, drug-likeness, SA Score, and alert profile."""

    __tablename__ = "substance_physchem"
    __table_args__ = (
        UniqueConstraint(
            "substance_id", "param_hash", name="uq_substance_physchem_cache"
        ),
        Index("ix_substance_physchem_sub", "substance_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    substance_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("substances.id", ondelete="CASCADE"), nullable=False
    )
    param_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    mw: Mapped[float] = mapped_column(Float, nullable=False)
    exact_mw: Mapped[float] = mapped_column(Float, nullable=False)
    clogp: Mapped[float] = mapped_column(Float, nullable=False)
    tpsa: Mapped[float] = mapped_column(Float, nullable=False)
    hbd: Mapped[int] = mapped_column(Integer, nullable=False)
    hba: Mapped[int] = mapped_column(Integer, nullable=False)
    rotatable_bonds: Mapped[int] = mapped_column(Integer, nullable=False)
    heavy_atoms: Mapped[int] = mapped_column(Integer, nullable=False)
    ring_count: Mapped[int] = mapped_column(Integer, nullable=False)
    aromatic_ring_count: Mapped[int] = mapped_column(Integer, nullable=False)
    fsp3: Mapped[float] = mapped_column(Float, nullable=False)
    qed: Mapped[float] = mapped_column(Float, nullable=False)
    sa_score: Mapped[float] = mapped_column(Float, nullable=False)
    lipinski_violations: Mapped[int] = mapped_column(Integer, nullable=False)
    lipinski_passed: Mapped[bool] = mapped_column(Boolean, nullable=False)
    veber_violations: Mapped[int] = mapped_column(Integer, nullable=False)
    veber_passed: Mapped[bool] = mapped_column(Boolean, nullable=False)
    pains_count: Mapped[int] = mapped_column(Integer, nullable=False)
    pains_passed: Mapped[bool] = mapped_column(Boolean, nullable=False)
    pains_alerts: Mapped[str | None] = mapped_column(Text, nullable=True)
    brenk_count: Mapped[int] = mapped_column(Integer, nullable=False)
    brenk_passed: Mapped[bool] = mapped_column(Boolean, nullable=False)
    brenk_alerts: Mapped[str | None] = mapped_column(Text, nullable=True)
    nih_count: Mapped[int] = mapped_column(Integer, nullable=False)
    nih_passed: Mapped[bool] = mapped_column(Boolean, nullable=False)
    nih_alerts: Mapped[str | None] = mapped_column(Text, nullable=True)
    computed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    substance: Mapped[Substance] = relationship(back_populates="physchem_profiles", lazy="raise")


class SubstanceAdmet(AdmetAiColumnsMixin, Base):
    """Full ADMET-AI 2.0.1 profile with explicit typed Float columns for all 104 endpoints."""

    __tablename__ = "substance_admet"
    __table_args__ = (
        UniqueConstraint(
            "substance_id",
            "engine",
            "model_version",
            "param_hash",
            name="uq_substance_admet_cache",
        ),
        Index("ix_substance_admet_sub", "substance_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    substance_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("substances.id", ondelete="CASCADE"), nullable=False
    )
    engine: Mapped[str] = mapped_column(String(32), default="admet_ai", nullable=False)
    model_version: Mapped[str] = mapped_column(String(32), nullable=False)
    param_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    artifact_key: Mapped[str | None] = mapped_column(
        String(512), ForeignKey("artifacts.key", ondelete="SET NULL"), nullable=True
    )
    computed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    substance: Mapped[Substance] = relationship(back_populates="admet_profiles", lazy="raise")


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

    docking_run: Mapped[DockingRun] = relationship(back_populates="run_poses", lazy="raise")
    docking_pose: Mapped[DockingPose] = relationship(back_populates="run_links", lazy="raise")


class MdSystem(Base):
    """Thermodynamic MD system (ReceptorFrame + ligand + structural cofactors/ions + solvent/membrane)."""

    __tablename__ = "md_systems"
    __table_args__ = (
        Index("ix_md_system_target", "target_id"),
        Index("ix_md_system_frame", "receptor_frame_id"),
        Index("ix_md_system_lig_state", "ligand_state_id"),
        Index("ix_md_system_lig_pose", "ligand_pose_id"),
    )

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
    ligand_pose_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("structural_poses.id", ondelete="SET NULL"), nullable=True
    )
    config_snapshot_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("config_snapshots.id", ondelete="SET NULL"), nullable=True
    )
    name: Mapped[str] = mapped_column(String(128), unique=True, index=True, nullable=False)
    state: Mapped[str] = mapped_column(String(32), default="raw", nullable=False)
    membrane: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    epik_state_penalty: Mapped[float | None] = mapped_column(Float, nullable=True)
    prime_mmgbsa_dg: Mapped[float | None] = mapped_column(Float, nullable=True)
    prime_lig_strain: Mapped[float | None] = mapped_column(Float, nullable=True)
    prime_total_dg: Mapped[float | None] = mapped_column(Float, nullable=True)
    gro_artifact_key: Mapped[str | None] = mapped_column(
        String(512), ForeignKey("artifacts.key", ondelete="SET NULL"), nullable=True
    )
    top_artifact_key: Mapped[str | None] = mapped_column(
        String(512), ForeignKey("artifacts.key", ondelete="SET NULL"), nullable=True
    )
    ndx_artifact_key: Mapped[str | None] = mapped_column(
        String(512), ForeignKey("artifacts.key", ondelete="SET NULL"), nullable=True
    )
    prmtop_artifact_key: Mapped[str | None] = mapped_column(
        String(512), ForeignKey("artifacts.key", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    target: Mapped[Target] = relationship(back_populates="md_systems", lazy="raise")
    receptor_frame: Mapped[ReceptorFrame] = relationship(back_populates="md_systems", lazy="raise")
    cofactors: Mapped[list[StructuralPose]] = relationship(
        secondary=md_system_cofactors, back_populates="cofactor_systems",
        passive_deletes=True,
        lazy="raise",
    )
    restraints: Mapped[list[SystemRestraint]] = relationship(
        back_populates="md_system", cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise",
    )
    chunks: Mapped[list[TrajectoryChunk]] = relationship(
        back_populates="md_system", cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise",
    )
    replicates: Mapped[list[TrajectoryReplicate]] = relationship(
        back_populates="md_system", cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise",
    )
    clustering_runs: Mapped[list[ClusteringRun]] = relationship(
        back_populates="md_system", cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise",
    )
    mmpbsa_replicates: Mapped[list[MmpbsaReplicate]] = relationship(
        back_populates="md_system", cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise",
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

    md_system: Mapped[MdSystem] = relationship(back_populates="restraints", lazy="raise")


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
        CheckConstraint(
            "status IN ('pending', 'completed', 'failed')",
            name="ck_trajectory_chunk_status",
        ),
        Index("ix_traj_chunk_sys_rep", "md_system_id", "replicate", "chunk_index"),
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
    tpr_artifact_key: Mapped[str | None] = mapped_column(
        String(512), ForeignKey("artifacts.key", ondelete="SET NULL"), nullable=True
    )
    xtc_artifact_key: Mapped[str | None] = mapped_column(
        String(512), ForeignKey("artifacts.key", ondelete="SET NULL"), nullable=True
    )
    cpt_artifact_key: Mapped[str | None] = mapped_column(
        String(512), ForeignKey("artifacts.key", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    md_system: Mapped[MdSystem] = relationship(back_populates="chunks", lazy="raise")


class TrajectoryReplicate(Base):
    """Cleaned trajectory, QC flag, and scalar stability metrics per `(MdSystem, replicate)`."""

    __tablename__ = "trajectory_replicates"
    __table_args__ = (
        UniqueConstraint("md_system_id", "replicate", name="uq_traj_rep_sys_rep"),
        CheckConstraint(
            "status IN ('raw', 'cleaned', 'drifted', 'disabled')",
            name="ck_traj_rep_status",
        ),
        Index("ix_traj_rep_sys_status", "md_system_id", "status"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    md_system_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("md_systems.id", ondelete="CASCADE"), nullable=False
    )
    replicate: Mapped[int] = mapped_column(Integer, nullable=False)
    name: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="raw", nullable=False)
    cleaned_end_ns: Mapped[float | None] = mapped_column(Float, nullable=True)

    clean_xtc_artifact_key: Mapped[str | None] = mapped_column(
        String(512), ForeignKey("artifacts.key", ondelete="SET NULL"), nullable=True
    )
    ref_pdb_artifact_key: Mapped[str | None] = mapped_column(
        String(512), ForeignKey("artifacts.key", ondelete="SET NULL"), nullable=True
    )
    clean_ndx_artifact_key: Mapped[str | None] = mapped_column(
        String(512), ForeignKey("artifacts.key", ondelete="SET NULL"), nullable=True
    )
    metrics_summary_artifact_key: Mapped[str | None] = mapped_column(
        String(512), ForeignKey("artifacts.key", ondelete="SET NULL"), nullable=True
    )
    rmsd_csv_artifact_key: Mapped[str | None] = mapped_column(
        String(512), ForeignKey("artifacts.key", ondelete="SET NULL"), nullable=True
    )
    rmsf_csv_artifact_key: Mapped[str | None] = mapped_column(
        String(512), ForeignKey("artifacts.key", ondelete="SET NULL"), nullable=True
    )
    contacts_csv_artifact_key: Mapped[str | None] = mapped_column(
        String(512), ForeignKey("artifacts.key", ondelete="SET NULL"), nullable=True
    )
    rmsd_plot_artifact_key: Mapped[str | None] = mapped_column(
        String(512), ForeignKey("artifacts.key", ondelete="SET NULL"), nullable=True
    )

    prot_bb_rmsd_mean_a: Mapped[float | None] = mapped_column(Float, nullable=True)
    prot_bb_rmsd_std_a: Mapped[float | None] = mapped_column(Float, nullable=True)
    prot_bb_rmsd_last_a: Mapped[float | None] = mapped_column(Float, nullable=True)
    lig_heavy_rmsd_mean_a: Mapped[float | None] = mapped_column(Float, nullable=True)
    lig_heavy_rmsd_last_a: Mapped[float | None] = mapped_column(Float, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, onupdate=_utc_now, nullable=False
    )

    md_system: Mapped[MdSystem] = relationship(back_populates="replicates", lazy="raise")


class ClusteringRun(Base):
    """Conformational phase-space partitioning of an MdSystem ensemble."""

    __tablename__ = "clustering_runs"
    __table_args__ = (
        UniqueConstraint("md_system_id", "name", name="uq_md_system_clustering_name"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    md_system_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("md_systems.id", ondelete="CASCADE"), nullable=False
    )
    name: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    feature_group: Mapped[str] = mapped_column(String(64), nullable=False)
    align_group: Mapped[str] = mapped_column(String(64), nullable=False)
    algorithm: Mapped[str] = mapped_column(String(32), nullable=False)
    dim_reduction: Mapped[str] = mapped_column(String(16), nullable=False)
    labels_artifact_key: Mapped[str] = mapped_column(
        String(512), ForeignKey("artifacts.key", ondelete="RESTRICT"), nullable=False
    )
    time_map_artifact_key: Mapped[str] = mapped_column(
        String(512), ForeignKey("artifacts.key", ondelete="RESTRICT"), nullable=False
    )
    start_ns: Mapped[float | None] = mapped_column(Float, nullable=True)
    sample_interval_ps: Mapped[float | None] = mapped_column(Float, nullable=True)
    stratify_summary_artifact_key: Mapped[str | None] = mapped_column(
        String(512), ForeignKey("artifacts.key", ondelete="SET NULL"), nullable=True
    )
    stratify_plot_artifact_key: Mapped[str | None] = mapped_column(
        String(512), ForeignKey("artifacts.key", ondelete="SET NULL"), nullable=True
    )
    stratify_ts_artifact_key: Mapped[str | None] = mapped_column(
        String(512), ForeignKey("artifacts.key", ondelete="SET NULL"), nullable=True
    )
    equilibrium_delta_g_mean: Mapped[float | None] = mapped_column(Float, nullable=True)
    equilibrium_delta_g_sem: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    md_system: Mapped[MdSystem] = relationship(back_populates="clustering_runs", lazy="raise")
    clusters: Mapped[list[TrajectoryCluster]] = relationship(
        back_populates="clustering_run", cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise",
    )


class TrajectoryCluster(Base):
    """Conformational macro-basin medoid identified within a ClusteringRun."""

    __tablename__ = "trajectory_clusters"
    __table_args__ = (Index("ix_traj_cluster_run", "clustering_run_id"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    clustering_run_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("clustering_runs.id", ondelete="CASCADE"), nullable=False
    )
    cluster_index: Mapped[int] = mapped_column(Integer, nullable=False)
    cluster_rank: Mapped[int] = mapped_column(Integer, nullable=False)
    population_fraction: Mapped[float] = mapped_column(Float, nullable=False)
    frame_count: Mapped[int] = mapped_column(Integer, nullable=False)
    medoid_replicate: Mapped[int] = mapped_column(Integer, nullable=False)
    medoid_frame: Mapped[int] = mapped_column(Integer, nullable=False)
    medoid_time_ns: Mapped[float] = mapped_column(Float, nullable=False)
    compactness_spread: Mapped[float] = mapped_column(Float, nullable=False)
    delta_g_mean: Mapped[float | None] = mapped_column(Float, nullable=True)
    delta_g_sem: Mapped[float | None] = mapped_column(Float, nullable=True)
    delta_g_std: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    clustering_run: Mapped[ClusteringRun] = relationship(back_populates="clusters", lazy="raise")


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
    start_ns: Mapped[float | None] = mapped_column(Float, nullable=True)
    sample_interval_ps: Mapped[float | None] = mapped_column(Float, nullable=True)
    csv_artifact_key: Mapped[str] = mapped_column(
        String(512), ForeignKey("artifacts.key", ondelete="RESTRICT"), nullable=False
    )
    decomp_csv_artifact_key: Mapped[str | None] = mapped_column(
        String(512), ForeignKey("artifacts.key", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    md_system: Mapped[MdSystem] = relationship(back_populates="mmpbsa_replicates", lazy="raise")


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
    StructuralPose.artifact_key,
    DockingPose.artifact_key,
    MdSystem.gro_artifact_key,
    MdSystem.top_artifact_key,
    MdSystem.ndx_artifact_key,
    MdSystem.prmtop_artifact_key,
    TrajectoryChunk.tpr_artifact_key,
    TrajectoryChunk.xtc_artifact_key,
    TrajectoryChunk.cpt_artifact_key,
    ClusteringRun.labels_artifact_key,
    ClusteringRun.time_map_artifact_key,
    ClusteringRun.stratify_summary_artifact_key,
    ClusteringRun.stratify_plot_artifact_key,
    ClusteringRun.stratify_ts_artifact_key,
    MmpbsaReplicate.csv_artifact_key,
    MmpbsaReplicate.decomp_csv_artifact_key,
    SubstanceAdmet.artifact_key,
):
    event.listen(_artifact_col, "set", _validate_non_scratch_key)


class ConfigOverride(Base):
    """Per-entity (target, frame, or md_system) Pydantic-validated configuration override."""

    __tablename__ = "config_overrides"
    __table_args__ = (
        UniqueConstraint(
            "scope_type", "scope_id", "dotted_key", name="uq_config_override_scope_key"
        ),
        CheckConstraint(
            "scope_type IN ('target', 'frame', 'system')",
            name="ck_config_override_scope_type",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    scope_type: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    scope_id: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    dotted_key: Mapped[str] = mapped_column(String(128), nullable=False)
    value_json: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, onupdate=_utc_now, nullable=False
    )
