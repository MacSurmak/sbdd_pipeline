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
    Integer,
    String,
    Table,
    Text,
    UniqueConstraint,
    event,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import declarative_base, relationship
from sqlalchemy.orm.attributes import Event
from sqlalchemy.pool import ConnectionPoolEntry
from core.runtime.executor import FORBIDDEN_SCRATCH_TOKENS

type JsonScalar = str | int | float | bool | None
type EnvValue = str | int | float | bool | list[str] | None
type ParamValue = (
    str | int | float | bool | list[int] | list[float] | list[str] | None
)

Base: Final = declarative_base()


@event.listens_for(Engine, "connect")
def set_sqlite_pragma(
    dbapi_connection: sqlite3.Connection,
    _connection_record: ConnectionPoolEntry,
) -> None:
    """Enforces foreign-key constraints on every SQLite connection."""
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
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


class Target(Base):
    """
    Biological macromolecular target / project container (e.g. 'RyR1', 'GAT1', 'EGFR').
    Holds the canonical reference FASTA sequence and owns all structural frames and systems.
    """

    __tablename__ = "targets"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String, unique=True, index=True, nullable=False)
    reference_sequence = Column(Text, nullable=True)
    description = Column(Text, nullable=True)
    created_at = Column(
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

    id = Column(Integer, primary_key=True, autoincrement=True)
    target_id = Column(
        Integer, ForeignKey("targets.id", ondelete="CASCADE"), nullable=False
    )
    name = Column(String, unique=True, index=True, nullable=False)
    source_type = Column(String, default="crystal", nullable=False)
    state = Column(String, default="raw", nullable=False)
    parent_frame_id = Column(
        Integer, ForeignKey("receptor_frames.id", ondelete="SET NULL"), nullable=True
    )
    source_trajectory_id = Column(
        Integer, ForeignKey("trajectories.id", ondelete="SET NULL"), nullable=True
    )
    feature_group = Column(String(64), nullable=True)
    align_group = Column(String(64), nullable=True)
    dim_reduction_method = Column(String(16), nullable=True)
    cluster_rank = Column(Integer, nullable=True)
    population = Column(Float, nullable=True)
    compactness_spread = Column(Float, nullable=True)
    path = Column(String, nullable=False)
    path_mae = Column(String, nullable=True)
    path_pdb = Column(String, nullable=True)
    created_at = Column(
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


class Substance(Base):
    """
    Abstract Chemical Substance (Parent 2D compound).
    Deduplicated across the entire database by Neutral Standard InChIKey.
    """

    __tablename__ = "substances"

    id = Column(Integer, primary_key=True, autoincrement=True)
    inchikey = Column(String(27), unique=True, index=True, nullable=False)
    smiles = Column(Text, nullable=False)
    name = Column(String, nullable=False)
    res_name = Column(String(8), nullable=False)
    substance_type = Column(String, default="ligand", nullable=False)
    state = Column(String, default="raw", nullable=False)
    batch_id = Column(String, nullable=True)
    path_mae = Column(String, nullable=True)
    path_sdf = Column(String, nullable=True)
    created_at = Column(
        DateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    states = relationship(
        "SubstanceState", back_populates="substance", cascade="all, delete-orphan"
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

    id = Column(Integer, primary_key=True, autoincrement=True)
    substance_id = Column(
        Integer, ForeignKey("substances.id", ondelete="CASCADE"), nullable=False
    )
    state_hash = Column(String(32), index=True, nullable=False)
    isomeric_smiles = Column(Text, nullable=False)
    formal_charge = Column(Integer, nullable=False)
    state = Column(String, default="raw", nullable=False)
    forcefield = Column(String(32), nullable=True)
    charge_method = Column(String(32), nullable=True)
    path_sdf = Column(String, nullable=True)
    path_mol2 = Column(String, nullable=True)
    path_frcmod = Column(String, nullable=True)
    created_at = Column(
        DateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    substance = relationship("Substance", back_populates="states")
    poses = relationship(
        "Pose", back_populates="substance_state", cascade="all, delete-orphan"
    )
    docked_poses = relationship(
        "DockedPose", back_populates="substance_state", cascade="all, delete-orphan"
    )


class Pose(Base):
    """
    Spatial 3D conformation of a specific `SubstanceState` inside a `ReceptorFrame` pocket.
    """

    __tablename__ = "poses"

    id = Column(Integer, primary_key=True, autoincrement=True)
    substance_state_id = Column(
        Integer, ForeignKey("substance_states.id", ondelete="CASCADE"), nullable=False
    )
    receptor_frame_id = Column(
        Integer, ForeignKey("receptor_frames.id", ondelete="CASCADE"), nullable=False
    )
    name = Column(String, unique=True, index=True, nullable=False)
    res_name = Column(String(8), nullable=False)
    origin = Column(String, default="crystal", nullable=False)
    state = Column(String, default="ready", nullable=False)
    parent_pose_id = Column(
        Integer, ForeignKey("poses.id", ondelete="SET NULL"), nullable=True
    )
    path = Column(String, nullable=False)
    path_sdf = Column(String, nullable=True)
    path_mae = Column(String, nullable=True)
    scores = Column(Text, default="{}", nullable=False)
    created_at = Column(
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

    id = Column(Integer, primary_key=True, autoincrement=True)
    target_id = Column(
        Integer, ForeignKey("targets.id", ondelete="CASCADE"), nullable=False
    )
    receptor_frame_id = Column(
        Integer, ForeignKey("receptor_frames.id", ondelete="CASCADE"), nullable=False
    )
    pose_id = Column(
        Integer, ForeignKey("poses.id", ondelete="SET NULL"), nullable=True
    )
    name = Column(String, unique=True, index=True, nullable=False)
    state = Column(String, default="raw", nullable=False)
    origin = Column(String, default="crystal", nullable=False)
    environment = Column(Text, default="{}", nullable=False)
    path_gro = Column(String, nullable=True)
    path_top = Column(String, nullable=True)
    path_ndx = Column(String, nullable=True)
    path_dry_prmtop = Column(String, nullable=True)
    created_at = Column(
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

    id = Column(Integer, primary_key=True, autoincrement=True)
    system_id = Column(
        Integer, ForeignKey("systems.id", ondelete="CASCADE"), nullable=False
    )
    name = Column(String, unique=True, index=True, nullable=False)
    replicate = Column(Integer, default=1, nullable=False)
    length_ns = Column(Float, default=0.0, nullable=False)
    raw_dir = Column(String, nullable=False)
    path_tpr = Column(String, nullable=False)
    path_clean_xtc = Column(String, nullable=True)
    path_ref_pdb = Column(String, nullable=True)
    status = Column(String, default="raw", nullable=False)
    created_at = Column(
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

    id = Column(Integer, primary_key=True, autoincrement=True)
    system_id = Column(
        Integer, ForeignKey("systems.id", ondelete="CASCADE"), nullable=False
    )
    name = Column(String, index=True, nullable=False)
    feature_group = Column(String(64), nullable=False)
    align_group = Column(String(64), nullable=False)
    algorithm = Column(String(32), nullable=False)
    dim_reduction = Column(String(16), nullable=False)
    start_ns = Column(Float, nullable=False, default=1.0)
    sample_interval_ps = Column(Float, nullable=False, default=500.0)
    parameters = Column(Text, default="{}", nullable=False)
    path_labels = Column(String, nullable=False)
    path_time_map = Column(String, nullable=False)
    created_at = Column(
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

    id = Column(Integer, primary_key=True, autoincrement=True)
    clustering_run_id = Column(
        Integer, ForeignKey("clustering_runs.id", ondelete="CASCADE"), nullable=False
    )
    cluster_index = Column(Integer, nullable=False)
    cluster_rank = Column(Integer, nullable=False)
    population_fraction = Column(Float, nullable=False)
    frame_count = Column(Integer, nullable=False)
    medoid_replicate = Column(String(64), nullable=False)
    medoid_frame = Column(Integer, nullable=False)
    medoid_time_ns = Column(Float, nullable=False)
    compactness_spread = Column(Float, nullable=False)
    delta_g_mean = Column(Float, nullable=True)
    delta_g_sem = Column(Float, nullable=True)
    delta_g_std = Column(Float, nullable=True)
    created_at = Column(
        DateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    clustering_run = relationship("ClusteringRun", back_populates="clusters")


class MmpbsaRun(Base):
    """
    Thermodynamic binding free energy evaluation across trajectory replicates.
    """

    __tablename__ = "mmpbsa_runs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    system_id = Column(
        Integer, ForeignKey("systems.id", ondelete="CASCADE"), nullable=False
    )
    start_ns = Column(Float, nullable=False)
    sample_interval_ps = Column(Float, nullable=False)
    temperature = Column(Float, nullable=False)
    salt_conc = Column(Float, nullable=False)
    path_csv = Column(String, nullable=False)
    delta_g_overall_mean = Column(Float, nullable=False)
    delta_g_overall_sem = Column(Float, nullable=False)
    delta_g_boltzmann_total = Column(Float, nullable=True)
    created_at = Column(
        DateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    system = relationship("System", back_populates="mmpbsa_runs")


class DockingRun(Base):
    """
    Analytical record of a virtual screening (`matrix`) or validation redocking (`self`) campaign.
    """

    __tablename__ = "docking_runs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String, unique=True, index=True, nullable=False)
    mode = Column(String(32), nullable=False)
    created_at = Column(
        DateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    docked_poses = relationship(
        "DockedPose", back_populates="docking_run", cascade="all, delete-orphan"
    )


class DockedPose(Base):
    """
    Individual 3D binding mode generated by a docking engine (Glide or Uni-Dock)
    for a specific `Substance` inside a `ReceptorFrame`.
    """

    __tablename__ = "docked_poses"
    __table_args__ = (
        UniqueConstraint(
            "docking_run_id",
            "receptor_frame_id",
            "substance_id",
            "engine",
            "mode_index",
            name="uq_docked_pose_mode",
        ),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    docking_run_id = Column(
        Integer, ForeignKey("docking_runs.id", ondelete="CASCADE"), nullable=False
    )
    receptor_frame_id = Column(
        Integer, ForeignKey("receptor_frames.id", ondelete="CASCADE"), nullable=False
    )
    substance_id = Column(
        Integer, ForeignKey("substances.id", ondelete="CASCADE"), nullable=False
    )
    substance_state_id = Column(
        Integer, ForeignKey("substance_states.id", ondelete="CASCADE"), nullable=True
    )
    engine = Column(String(16), nullable=False)
    mode_index = Column(Integer, nullable=False)
    glide_score = Column(Float, nullable=True)
    vina_affinity = Column(Float, nullable=True)
    cnn_score = Column(Float, nullable=True)
    cnn_affinity = Column(Float, nullable=True)
    mmgbsa_dg_bind = Column(Float, nullable=True)
    lig_strain_energy = Column(Float, nullable=True)
    insitu_rmsd = Column(Float, nullable=True)
    cross_engine_rmsd = Column(Float, nullable=True)
    consensus_score = Column(Float, nullable=True)
    path_sdf = Column(String, nullable=False)
    created_at = Column(
        DateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    docking_run = relationship("DockingRun", back_populates="docked_poses")
    receptor_frame = relationship("ReceptorFrame", back_populates="docked_poses")
    substance = relationship("Substance", back_populates="docked_poses")
    substance_state = relationship("SubstanceState", back_populates="docked_poses")


type OrmEntity = (
    Target
    | ReceptorFrame
    | Substance
    | SubstanceState
    | Pose
    | System
    | Trajectory
    | ClusteringRun
    | TrajectoryCluster
    | MmpbsaRun
    | DockingRun
    | DockedPose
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
