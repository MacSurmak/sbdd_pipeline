"""
=========================================================================================
MODULE: core.db.models
=========================================================================================
ARCHITECTURAL ROLE & 3NF RELATIONAL INVARIANTS:
  Defines the complete Third Normal Form (3NF) relational schema for the SBDD platform:
    1. Orthogonal Entity Separation:
       - `Target`: Abstract biological macromolecule (FASTA reference sequence).
       - `ReceptorFrame`: Specific 3D protein conformation (crystal, healed, NMR, MD medoid).
       - `Substance`: Abstract 2D chemical compound deduplicated by neutral Standard InChIKey.
       - `SubstanceState`: Physical 3D microstate (protomer/tautomer/charge) keyed by SHA-256
         `state_hash` and holding cached AMBER/OpenFF topology paths (`mol2`, `frcmod`).
       - `Pose`: Spatial 3D coordinates of a `SubstanceState` inside a `ReceptorFrame`.
       - `System`: Thermodynamic simulation unit (`ReceptorFrame` + optional ligand `Pose`
         + structural cofactor/ion `Pose` collection via `system_cofactors`).
       - `Trajectory`, `ClusteringRun`, `TrajectoryCluster`, `MmpbsaRun`, `DockingRun`,
         `DockedPose`: Analytical and dynamical lineage records.
    2. Zero Scratch Leakage Invariant:
       An SQLAlchemy attribute-set event listener (`_validate_non_scratch_path`) is
       attached to every file-path column across all models. Any attempt to persist an
       ephemeral Nextflow (`/work/`, `.nextflow`) or Slurm (`/tmp/`, `slurm_tmp`) path
       immediately raises a fatal `ValueError` before the transaction can be flushed.
=========================================================================================
"""

from datetime import datetime, timezone
import json
import sqlite3
from typing import Final
from sqlalchemy import (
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
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.orm.attributes import Event
from sqlalchemy.pool import ConnectionPoolEntry
from core.runtime.executor import FORBIDDEN_SCRATCH_TOKENS

type JsonScalar = str | int | float | bool | None
type EnvValue = str | int | float | bool | list[str] | None
type ParamValue = (
    str | int | float | bool | list[int] | list[float] | list[str] | None
)


class Base(DeclarativeBase):
    """Declarative base for 3NF SQLite SBDD ORM models."""


@event.listens_for(Engine, "connect")
def set_sqlite_pragma(
    dbapi_connection: sqlite3.Connection,
    _connection_record: ConnectionPoolEntry,
) -> None:
    """
    Enforces 3NF foreign-key constraints, WAL concurrency, and high-throughput
    memory/cache tuning on every SQLite connection.
    """
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.execute("PRAGMA busy_timeout=30000")
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA synchronous=NORMAL")
    cursor.execute("PRAGMA cache_size=-131072")
    cursor.execute("PRAGMA temp_store=MEMORY")
    cursor.execute("PRAGMA mmap_size=536870912")
    cursor.close()


system_cofactors: Final[Table] = Table(
    "system_cofactors",
    Base.metadata,
    Column(
        "system_id",
        Integer,
        ForeignKey("systems.id", ondelete="CASCADE"),
        primary_key=True,
    ),
    Column(
        "pose_id", Integer, ForeignKey("poses.id", ondelete="CASCADE"), primary_key=True
    ),
)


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


class Target(Base):
    """
    Biological macromolecular target / project container (e.g. 'RyR1', 'GAT1', 'EGFR').
    Holds the canonical reference FASTA sequence and owns all structural frames and systems.
    """

    __tablename__ = "targets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String, unique=True, index=True, nullable=False)
    reference_sequence: Mapped[str | None] = mapped_column(Text, nullable=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    frames = relationship(
        "ReceptorFrame", back_populates="target", cascade="all, delete-orphan"
    )
    systems = relationship(
        "System", back_populates="target", cascade="all, delete-orphan"
    )


class ReceptorFrame(Base):
    """
    Specific 3D conformation of a Target (crystal model, NMR model, MD medoid, healed structure).
    Stores validated paths to both Maestro MAE and PDB v3.3 deliverables.
    """

    __tablename__ = "receptor_frames"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    target_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("targets.id", ondelete="CASCADE"), nullable=False
    )
    name: Mapped[str] = mapped_column(String, unique=True, index=True, nullable=False)
    source_type: Mapped[str] = mapped_column(String, default="crystal", nullable=False)
    state: Mapped[str] = mapped_column(String, default="raw", nullable=False)
    parent_frame_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("receptor_frames.id", ondelete="SET NULL"), nullable=True
    )
    source_trajectory_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("trajectories.id", ondelete="SET NULL"), nullable=True
    )
    feature_group: Mapped[str | None] = mapped_column(String(64), nullable=True)
    align_group: Mapped[str | None] = mapped_column(String(64), nullable=True)
    dim_reduction_method: Mapped[str | None] = mapped_column(String(16), nullable=True)
    cluster_rank: Mapped[int | None] = mapped_column(Integer, nullable=True)
    population: Mapped[float | None] = mapped_column(Float, nullable=True)
    compactness_spread: Mapped[float | None] = mapped_column(Float, nullable=True)
    path: Mapped[str] = mapped_column(String, nullable=False)
    path_mae: Mapped[str | None] = mapped_column(String, nullable=True)
    path_pdb: Mapped[str | None] = mapped_column(String, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    target = relationship("Target", back_populates="frames")
    source_trajectory = relationship("Trajectory", foreign_keys=[source_trajectory_id])
    parent_frame = relationship(
        "ReceptorFrame", remote_side=[id], backref="derived_frames"
    )
    poses = relationship(
        "Pose", back_populates="receptor_frame", cascade="all, delete-orphan"
    )
    systems = relationship(
        "System", back_populates="receptor_frame", cascade="all, delete-orphan"
    )
    docked_poses = relationship(
        "DockedPose", back_populates="receptor_frame", cascade="all, delete-orphan"
    )


class Library(Base):
    """
    Named screening library tag linked Many-to-Many with deduplicated `Substance` entities.
    """

    __tablename__ = "libraries"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String, unique=True, index=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    substances = relationship(
        "Substance", secondary=library_substances, back_populates="libraries"
    )


class Substance(Base):
    """
    Abstract Chemical Substance (Parent 2D compound).
    Deduplicated across the entire database by Neutral Standard InChIKey.
    Library membership is strictly modeled via the Many-to-Many `library_substances` table.
    """

    __tablename__ = "substances"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    inchikey: Mapped[str] = mapped_column(
        String(27), unique=True, index=True, nullable=False
    )
    smiles: Mapped[str] = mapped_column(Text, nullable=False)
    name: Mapped[str] = mapped_column(String, nullable=False)
    res_name: Mapped[str] = mapped_column(String(8), nullable=False)
    substance_type: Mapped[str] = mapped_column(
        String, default="ligand", nullable=False
    )
    state: Mapped[str] = mapped_column(String, default="raw", nullable=False)
    path_mae: Mapped[str | None] = mapped_column(String, nullable=True)
    path_sdf: Mapped[str | None] = mapped_column(String, nullable=True)
    sdf_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    libraries = relationship(
        "Library", secondary=library_substances, back_populates="substances"
    )
    states = relationship(
        "SubstanceState", back_populates="substance", cascade="all, delete-orphan"
    )
    epik_runs = relationship(
        "EpikRun", back_populates="substance", cascade="all, delete-orphan"
    )
    docked_poses = relationship(
        "DockedPose", back_populates="substance", cascade="all, delete-orphan"
    )


class SubstanceState(Base):
    """
    Specific Chemical Microstate (Protomer, Tautomer, Stereoisomer, Ionization state).
    Keyed deterministically by `state_hash` (SHA-256 of RDKit Isomeric Canonical SMILES).
    Acts as the single quantum and force-field invariant for `mol2` and `frcmod` parameters.
    """

    __tablename__ = "substance_states"
    __table_args__ = (
        UniqueConstraint(
            "substance_id", "state_hash", name="uq_substance_state_hash"
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    substance_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("substances.id", ondelete="CASCADE"), nullable=False
    )
    state_hash: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    isomeric_smiles: Mapped[str] = mapped_column(Text, nullable=False)
    formal_charge: Mapped[int] = mapped_column(Integer, nullable=False)
    state: Mapped[str] = mapped_column(String, default="raw", nullable=False)
    forcefield: Mapped[str | None] = mapped_column(String(32), nullable=True)
    charge_method: Mapped[str | None] = mapped_column(String(32), nullable=True)
    path_sdf: Mapped[str | None] = mapped_column(String, nullable=True)
    path_mol2: Mapped[str | None] = mapped_column(String, nullable=True)
    path_frcmod: Mapped[str | None] = mapped_column(String, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    substance = relationship("Substance", back_populates="states")
    epik_run_states = relationship(
        "EpikRunState", back_populates="substance_state", cascade="all, delete-orphan"
    )
    poses = relationship(
        "Pose", back_populates="substance_state", cascade="all, delete-orphan"
    )
    docked_poses = relationship(
        "DockedPose", back_populates="substance_state", cascade="all, delete-orphan"
    )


class EpikRun(Base):
    """
    Deterministic cache record for an aqueous Epik enumeration parameterized by
    `(substance_id, target_ph, ph_tolerance, max_states)`.
    """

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
        DateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    substance = relationship("Substance", back_populates="epik_runs")
    run_states = relationship(
        "EpikRunState", back_populates="epik_run", cascade="all, delete-orphan"
    )


class EpikRunState(Base):
    """
    pH-dependent Epik state penalty and Boltzmann population for a `SubstanceState`
    within a specific `EpikRun`.
    """

    __tablename__ = "epik_run_states"
    __table_args__ = (
        UniqueConstraint(
            "epik_run_id",
            "substance_state_id",
            name="uq_epik_run_state",
        ),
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
        DateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    epik_run = relationship("EpikRun", back_populates="run_states")
    substance_state = relationship("SubstanceState", back_populates="epik_run_states")


class Pose(Base):
    """
    Spatial 3D conformation of a specific `SubstanceState` inside a `ReceptorFrame` pocket.
    """

    __tablename__ = "poses"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    substance_state_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("substance_states.id", ondelete="CASCADE"), nullable=False
    )
    receptor_frame_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("receptor_frames.id", ondelete="CASCADE"), nullable=False
    )
    name: Mapped[str] = mapped_column(String, unique=True, index=True, nullable=False)
    res_name: Mapped[str] = mapped_column(String(8), nullable=False)
    origin: Mapped[str] = mapped_column(String, default="crystal", nullable=False)
    state: Mapped[str] = mapped_column(String, default="ready", nullable=False)
    parent_pose_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("poses.id", ondelete="SET NULL"), nullable=True
    )
    path: Mapped[str] = mapped_column(String, nullable=False)
    path_sdf: Mapped[str | None] = mapped_column(String, nullable=True)
    path_mae: Mapped[str | None] = mapped_column(String, nullable=True)
    scores: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    substance_state = relationship("SubstanceState", back_populates="poses")
    receptor_frame = relationship("ReceptorFrame", back_populates="poses")
    parent_pose = relationship("Pose", remote_side=[id], backref="derived_poses")
    systems = relationship("System", back_populates="pose")

    @property
    def substance(self) -> Substance | None:
        return self.substance_state.substance if self.substance_state else None

    @property
    def formal_charge(self) -> int:
        return self.substance_state.formal_charge if self.substance_state else 0

    @property
    def path_mol2(self) -> str | None:
        return self.substance_state.path_mol2 if self.substance_state else None

    @property
    def path_frcmod(self) -> str | None:
        return self.substance_state.path_frcmod if self.substance_state else None

    @property
    def scores_dict(self) -> dict[str, JsonScalar]:
        if not self.scores:
            return {}
        return json.loads(self.scores)

    @scores_dict.setter
    def scores_dict(self, val: dict[str, JsonScalar]) -> None:
        self.scores = json.dumps(val if val is not None else {})


class System(Base):
    """
    Thermodynamic physical unit for MD simulation:
    `ReceptorFrame` + optional active ligand `Pose` + cofactor/ion `Pose` collection.
    """

    __tablename__ = "systems"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    target_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("targets.id", ondelete="CASCADE"), nullable=False
    )
    receptor_frame_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("receptor_frames.id", ondelete="CASCADE"), nullable=False
    )
    pose_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("poses.id", ondelete="SET NULL"), nullable=True
    )
    name: Mapped[str] = mapped_column(String, unique=True, index=True, nullable=False)
    state: Mapped[str] = mapped_column(String, default="raw", nullable=False)
    origin: Mapped[str] = mapped_column(String, default="crystal", nullable=False)
    environment: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    path_gro: Mapped[str | None] = mapped_column(String, nullable=True)
    path_top: Mapped[str | None] = mapped_column(String, nullable=True)
    path_ndx: Mapped[str | None] = mapped_column(String, nullable=True)
    path_dry_prmtop: Mapped[str | None] = mapped_column(String, nullable=True)
    epik_state_penalty: Mapped[float | None] = mapped_column(Float, nullable=True)
    prime_mmgbsa_dg: Mapped[float | None] = mapped_column(Float, nullable=True)
    prime_lig_strain: Mapped[float | None] = mapped_column(Float, nullable=True)
    prime_total_dg: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    target = relationship("Target", back_populates="systems")
    receptor_frame = relationship("ReceptorFrame", back_populates="systems")
    pose = relationship("Pose", back_populates="systems")
    cofactors = relationship(
        "Pose", secondary=system_cofactors, backref="cofactor_systems"
    )
    trajectories = relationship(
        "Trajectory", back_populates="system", cascade="all, delete-orphan"
    )
    clustering_runs = relationship(
        "ClusteringRun", back_populates="system", cascade="all, delete-orphan"
    )
    mmpbsa_runs = relationship(
        "MmpbsaRun", back_populates="system", cascade="all, delete-orphan"
    )

    @property
    def environment_dict(self) -> dict[str, EnvValue]:
        if not self.environment:
            return {}
        return json.loads(self.environment)

    @environment_dict.setter
    def environment_dict(self, val: dict[str, EnvValue]) -> None:
        self.environment = json.dumps(val if val is not None else {})


class Trajectory(Base):
    """
    Molecular Dynamics simulation replicate linked to a physical `System`.
    """

    __tablename__ = "trajectories"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    system_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("systems.id", ondelete="CASCADE"), nullable=False
    )
    name: Mapped[str] = mapped_column(String, unique=True, index=True, nullable=False)
    replicate: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    length_ns: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    raw_dir: Mapped[str] = mapped_column(String, nullable=False)
    path_tpr: Mapped[str] = mapped_column(String, nullable=False)
    path_clean_xtc: Mapped[str | None] = mapped_column(String, nullable=True)
    path_ref_pdb: Mapped[str | None] = mapped_column(String, nullable=True)
    status: Mapped[str] = mapped_column(String, default="raw", nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    system = relationship("System", back_populates="trajectories")


class ClusteringRun(Base):
    """
    Analytical partitioning of trajectory phase space into conformational macro-basins.
    """

    __tablename__ = "clustering_runs"
    __table_args__ = (
        UniqueConstraint("system_id", "name", name="uq_system_clustering_name"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    system_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("systems.id", ondelete="CASCADE"), nullable=False
    )
    name: Mapped[str] = mapped_column(String, index=True, nullable=False)
    feature_group: Mapped[str] = mapped_column(String(64), nullable=False)
    align_group: Mapped[str] = mapped_column(String(64), nullable=False)
    algorithm: Mapped[str] = mapped_column(String(32), nullable=False)
    dim_reduction: Mapped[str] = mapped_column(String(16), nullable=False)
    start_ns: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    sample_interval_ps: Mapped[float] = mapped_column(
        Float, nullable=False, default=500.0
    )
    parameters: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    path_labels: Mapped[str] = mapped_column(String, nullable=False)
    path_time_map: Mapped[str] = mapped_column(String, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    system = relationship("System", back_populates="clustering_runs")
    clusters = relationship(
        "TrajectoryCluster",
        back_populates="clustering_run",
        cascade="all, delete-orphan",
    )

    @property
    def parameters_dict(self) -> dict[str, ParamValue]:
        if not self.parameters:
            return {}
        return json.loads(self.parameters)

    @parameters_dict.setter
    def parameters_dict(self, val: dict[str, ParamValue]) -> None:
        self.parameters = json.dumps(val if val is not None else {})


class TrajectoryCluster(Base):
    """
    Specific conformational macro-basin identified within a `ClusteringRun`.
    """

    __tablename__ = "trajectory_clusters"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    clustering_run_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("clustering_runs.id", ondelete="CASCADE"), nullable=False
    )
    cluster_index: Mapped[int] = mapped_column(Integer, nullable=False)
    cluster_rank: Mapped[int] = mapped_column(Integer, nullable=False)
    population_fraction: Mapped[float] = mapped_column(Float, nullable=False)
    frame_count: Mapped[int] = mapped_column(Integer, nullable=False)
    medoid_replicate: Mapped[str] = mapped_column(String(64), nullable=False)
    medoid_frame: Mapped[int] = mapped_column(Integer, nullable=False)
    medoid_time_ns: Mapped[float] = mapped_column(Float, nullable=False)
    compactness_spread: Mapped[float] = mapped_column(Float, nullable=False)
    delta_g_mean: Mapped[float | None] = mapped_column(Float, nullable=True)
    delta_g_sem: Mapped[float | None] = mapped_column(Float, nullable=True)
    delta_g_std: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    clustering_run = relationship("ClusteringRun", back_populates="clusters")


class MmpbsaRun(Base):
    """
    Thermodynamic binding free energy evaluation across trajectory replicates.
    """

    __tablename__ = "mmpbsa_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    system_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("systems.id", ondelete="CASCADE"), nullable=False
    )
    start_ns: Mapped[float] = mapped_column(Float, nullable=False)
    sample_interval_ps: Mapped[float] = mapped_column(Float, nullable=False)
    temperature: Mapped[float] = mapped_column(Float, nullable=False)
    salt_conc: Mapped[float] = mapped_column(Float, nullable=False)
    path_csv: Mapped[str] = mapped_column(String, nullable=False)
    delta_g_overall_mean: Mapped[float] = mapped_column(Float, nullable=False)
    delta_g_overall_sem: Mapped[float] = mapped_column(Float, nullable=False)
    delta_g_equilibrium_mean: Mapped[float | None] = mapped_column(Float, nullable=True)
    delta_g_equilibrium_sem: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    system = relationship("System", back_populates="mmpbsa_runs")


class DockingRun(Base):
    """
    Analytical record of a virtual screening (`matrix`) or validation redocking (`self`) campaign.
    Links Many-to-Many to immutable cached `DockedPose` records via `DockingRunPose`.
    """

    __tablename__ = "docking_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String, unique=True, index=True, nullable=False)
    mode: Mapped[str] = mapped_column(String(32), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    run_poses = relationship(
        "DockingRunPose", back_populates="docking_run", cascade="all, delete-orphan"
    )

    @property
    def docked_poses(self) -> list["DockedPose"]:
        """Returns all immutable `DockedPose` records attached to this analytical run."""
        return [rp.docked_pose for rp in self.run_poses]


class DockedPose(Base):
    """
    Immutable physical 3D binding mode cached strictly by `(receptor_frame_id, substance_id,
    engine, param_hash, mode_index)`. Uni-Dock is the primary engine; Glide, GNINA, and
    Prime MM-GBSA score columns are retained strictly for legacy/optional compatibility.
    """

    __tablename__ = "docked_poses"
    __table_args__ = (
        UniqueConstraint(
            "receptor_frame_id",
            "substance_id",
            "engine",
            "param_hash",
            "mode_index",
            name="uq_docked_pose_cache",
        ),
        Index(
            "ix_dp_cache_cover",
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
    engine: Mapped[str] = mapped_column(String(16), nullable=False)
    param_hash: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    mode_index: Mapped[int] = mapped_column(Integer, nullable=False)
    glide_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    vina_affinity: Mapped[float | None] = mapped_column(Float, nullable=True)
    cnn_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    cnn_affinity: Mapped[float | None] = mapped_column(Float, nullable=True)
    mmgbsa_dg_bind: Mapped[float | None] = mapped_column(Float, nullable=True)
    lig_strain_energy: Mapped[float | None] = mapped_column(Float, nullable=True)
    insitu_rmsd: Mapped[float | None] = mapped_column(Float, nullable=True)
    cross_engine_rmsd: Mapped[float | None] = mapped_column(Float, nullable=True)
    path_sdf: Mapped[str] = mapped_column(String, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    run_links = relationship(
        "DockingRunPose", back_populates="docked_pose", cascade="all, delete-orphan"
    )
    receptor_frame = relationship("ReceptorFrame", back_populates="docked_poses")
    substance = relationship("Substance", back_populates="docked_poses")
    substance_state = relationship("SubstanceState", back_populates="docked_poses")


class DockingRunPose(Base):
    """
    Many-to-Many association linking an analytical `DockingRun` to immutable cached
    `DockedPose` records so deleting a run never destroys cached docking poses.
    """

    __tablename__ = "docking_run_poses"
    __table_args__ = (
        Index("ix_drp_pose", "docked_pose_id", "docking_run_id"),
    )

    docking_run_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("docking_runs.id", ondelete="CASCADE"), primary_key=True
    )
    docked_pose_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("docked_poses.id", ondelete="CASCADE"), primary_key=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    docking_run = relationship("DockingRun", back_populates="run_poses")
    docked_pose = relationship("DockedPose", back_populates="run_links")


type OrmEntity = (
    Target
    | ReceptorFrame
    | Substance
    | SubstanceState
    | EpikRun
    | EpikRunState
    | Pose
    | System
    | Trajectory
    | ClusteringRun
    | TrajectoryCluster
    | MmpbsaRun
    | Library
    | DockingRun
    | DockedPose
    | DockingRunPose
)


def _validate_non_scratch_path(
    target: OrmEntity,
    value: str | None,
    _oldvalue: str | None,
    initiator: Event,
) -> None:
    """
    Absolute ORM barrier between ephemeral Nextflow/Slurm scratch and permanent DB records.
    """
    if value:
        val_str = str(value)
        for token in FORBIDDEN_SCRATCH_TOKENS:
            if token in val_str:
                col_name = initiator.key if hasattr(initiator, "key") else "path"
                cls_name = target.__class__.__name__
                raise ValueError(
                    f"FATAL DB INTEGRITY VIOLATION: Ephemeral scratch path detected in {cls_name}.{col_name}: '{val_str}'! "
                    f"Only validated, permanent project deliverables may be recorded in SQLite 3NF."
                )


for _model_attr in (
    ReceptorFrame.path,
    ReceptorFrame.path_mae,
    ReceptorFrame.path_pdb,
    Substance.path_mae,
    Substance.path_sdf,
    SubstanceState.path_sdf,
    SubstanceState.path_mol2,
    SubstanceState.path_frcmod,
    Pose.path,
    Pose.path_sdf,
    Pose.path_mae,
    System.path_gro,
    System.path_top,
    System.path_ndx,
    System.path_dry_prmtop,
    Trajectory.raw_dir,
    Trajectory.path_tpr,
    Trajectory.path_clean_xtc,
    Trajectory.path_ref_pdb,
    ClusteringRun.path_labels,
    ClusteringRun.path_time_map,
    MmpbsaRun.path_csv,
    DockedPose.path_sdf,
):
    event.listen(_model_attr, "set", _validate_non_scratch_path)
