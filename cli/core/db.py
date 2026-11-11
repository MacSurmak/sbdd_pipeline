"""
File: cli/core/db.py
Description: Clean 3NF SBDD Project Relational Database Schema.
Enforces surrogate integer primary keys, foreign key constraints, and state lineage.
Zero string-based foreign keys. Zero suffix renaming hacks.
"""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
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
    create_engine,
    event,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, declarative_base, relationship, sessionmaker
from sqlalchemy.orm.attributes import Event
from sqlalchemy.pool import ConnectionPoolEntry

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
    """Enforce foreign key constraints in SQLite."""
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
    Biological macromolecular target / project folder (e.g. 'RyR1', 'TSPO', 'EGFR').
    Contains no coordinate files; acts strictly as an abstract metadata container.
    """

    __tablename__ = "targets"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String, unique=True, index=True, nullable=False)
    reference_sequence = Column(Text, nullable=True)  # SSOT Target FASTA sequence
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
    Specific 3D structure of a Target (crystal model, NMR model, MD centroid, AlphaFold).
    All frames are peer entities under their parent Target.
    Stores explicit, validated paths to both Maestro MAE and PDB deliverables.
    """

    __tablename__ = "receptor_frames"

    id = Column(Integer, primary_key=True, autoincrement=True)
    target_id = Column(
        Integer, ForeignKey("targets.id", ondelete="CASCADE"), nullable=False
    )
    name = Column(String, unique=True, index=True, nullable=False)
    source_type = Column(
        String, default="crystal", nullable=False
    )  # crystal, nmr, md_centroid, docking_receptor, crystal_healed
    state = Column(String, default="raw", nullable=False)  # broken, raw, ready
    parent_frame_id = Column(
        Integer, ForeignKey("receptor_frames.id", ondelete="SET NULL"), nullable=True
    )
    source_trajectory_id = Column(
        Integer, ForeignKey("trajectories.id", ondelete="SET NULL"), nullable=True
    )
    feature_group = Column(
        String(64), nullable=True
    )  # Selection group for coordinates (e.g. Pocket, Backbone, Ligand)
    align_group = Column(
        String(64), nullable=True
    )  # Basis group for superimposition (e.g. Backbone, C-alpha)
    dim_reduction_method = Column(String(16), nullable=True)  # 'pca' or 'tica'
    cluster_rank = Column(
        Integer, nullable=True
    )  # Medoid population ranking (1, 2, 3...)
    population = Column(
        Float, nullable=True
    )  # Exact Boltzmann ensemble fraction (0.0 to 1.0)
    compactness_spread = Column(
        Float, nullable=True
    )  # Intra-cluster coordinate spread (Å)
    path = Column(String, nullable=False)  # Canonical primary path
    path_mae = Column(
        String, nullable=True
    )  # Validated MAE deliverable for Glide/Prime
    path_pdb = Column(
        String, nullable=True
    )  # Validated PDB deliverable for GNINA/tLEaP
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
    Acts strictly as a catalogue-level container for all chemical microstates.
    """

    __tablename__ = "substances"

    id = Column(Integer, primary_key=True, autoincrement=True)
    inchikey = Column(String(27), unique=True, index=True, nullable=False)
    smiles = Column(Text, nullable=False)
    name = Column(String, nullable=False)
    res_name = Column(String(8), nullable=False)
    substance_type = Column(
        String, default="ligand", nullable=False
    )  # 'ligand', 'cofactor', 'ion'
    state = Column(String, default="raw", nullable=False)  # 'raw', 'ready'
    batch_id = Column(String, nullable=True)
    path_mae = Column(String, nullable=True)  # Prepared .maegz for LigPrep
    path_sdf = Column(String, nullable=True)  # Prepared .sdf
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
    Keyed deterministically by state_hash (SHA-256 of RDKit Isomeric Canonical SMILES).
    Acts as the single quantum invariant for GAFF2 force field parameters and AM1-BCC charges.
    """

    __tablename__ = "substance_states"

    id = Column(Integer, primary_key=True, autoincrement=True)
    substance_id = Column(
        Integer, ForeignKey("substances.id", ondelete="CASCADE"), nullable=False
    )
    state_hash = Column(String(32), index=True, nullable=False)
    isomeric_smiles = Column(Text, nullable=False)
    formal_charge = Column(
        Integer, nullable=False
    )  # Exact net charge for -nc in Antechamber
    state = Column(String, default="raw", nullable=False)  # 'raw', 'ready'
    forcefield = Column(String(32), nullable=True)  # e.g. 'openff-2.3.0', 'gaff2'
    charge_method = Column(String(32), nullable=True)  # e.g. 'resp', 'ashgc', 'bcc'
    path_sdf = Column(
        String, nullable=True
    )  # 3D reference conformer for this specific state
    path_mol2 = Column(String, nullable=True)  # Validated AMBER mol2 topology
    path_frcmod = Column(String, nullable=True)  # Validated AMBER frcmod parameters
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
    Spatial 3D conformation of a specific SubstanceState in a ReceptorFrame pocket.
    Contains Cartesian coordinates (x, y, z) while delegating chemical topology to SubstanceState.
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
    origin = Column(
        String, default="crystal", nullable=False
    )  # crystal, docking_glide, docking_gnina, md_cluster
    state = Column(String, default="ready", nullable=False)  # raw, ready
    parent_pose_id = Column(
        Integer, ForeignKey("poses.id", ondelete="SET NULL"), nullable=True
    )
    path = Column(String, nullable=False)  # Canonical primary path
    path_sdf = Column(String, nullable=True)  # Validated SDF deliverable
    path_mae = Column(String, nullable=True)  # Validated MAE deliverable
    scores = Column(Text, default="{}", nullable=False)  # JSON dict of scoring metrics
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
    Thermodynamic physical unit for simulation or evaluation:
    ReceptorFrame + optional Pose (NULL = Apo, Not NULL = Holo).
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
    state = Column(String, default="raw", nullable=False)  # raw, ready
    origin = Column(
        String, default="crystal", nullable=False
    )  # crystal, docking, md_cluster
    environment = Column(
        Text, default="{}", nullable=False
    )  # JSON membrane/solvent specs
    path_gro = Column(String, nullable=True)  # Prepared canonical coordinate file
    path_top = Column(String, nullable=True)  # Prepared canonical topology file
    path_ndx = Column(String, nullable=True)  # Prepared canonical index file
    path_dry_prmtop = Column(
        String, nullable=True
    )  # Validated AMBER dry complex topology for MM-PBSA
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
    Molecular Dynamics simulation replicate linked to a physical System.
    Raw chunks live in raw_dir; cleaned trajectory without solvent lives in path_clean_xtc.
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
    status = Column(String, default="raw", nullable=False)  # raw, cleaned, error
    created_at = Column(
        DateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    system = relationship("System", back_populates="trajectories")


class ClusteringRun(Base):
    """
    Analytical partitioning of trajectory phase space into conformational macro-basins.
    Independent of 3D frame generation: stores manifold parameters and label assignments.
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
    feature_group = Column(String(64), nullable=False)  # Ligand, Pocket, Backbone
    align_group = Column(String(64), nullable=False)  # Backbone, C-alpha
    algorithm = Column(
        String(32), nullable=False
    )  # hdbscan, hierarchical, auto_kmeans, kmeans
    dim_reduction = Column(String(16), nullable=False)  # pca, tica, none
    start_ns = Column(Float, nullable=False, default=1.0)
    sample_interval_ps = Column(Float, nullable=False, default=500.0)
    parameters = Column(Text, default="{}", nullable=False)
    path_labels = Column(String, nullable=False)  # Validated path to cluster_labels.npy
    path_time_map = Column(
        String, nullable=False
    )  # Validated path to frame_time_map.json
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
    Specific conformational macro-basin identified within a ClusteringRun.
    Stores geometric population, medoid information, and stratified thermodynamic energies.
    """

    __tablename__ = "trajectory_clusters"

    id = Column(Integer, primary_key=True, autoincrement=True)
    clustering_run_id = Column(
        Integer, ForeignKey("clustering_runs.id", ondelete="CASCADE"), nullable=False
    )
    cluster_index = Column(Integer, nullable=False)  # Internal index (0, 1, 2...)
    cluster_rank = Column(
        Integer, nullable=False
    )  # Population rank (1 = major basin, 2...)
    population_fraction = Column(
        Float, nullable=False
    )  # Fraction of trajectory frames (0.0 to 1.0)
    frame_count = Column(Integer, nullable=False)  # Exact frame count in basin
    medoid_replicate = Column(String(64), nullable=False)
    medoid_frame = Column(Integer, nullable=False)
    medoid_time_ns = Column(Float, nullable=False)
    compactness_spread = Column(Float, nullable=False)  # Mean RMSD spread to medoid (Å)
    delta_g_mean = Column(Float, nullable=True)  # Stratified MM-PBSA mean (kcal/mol)
    delta_g_sem = Column(Float, nullable=True)  # Standard error of mean
    delta_g_std = Column(Float, nullable=True)  # Standard deviation
    created_at = Column(
        DateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    clustering_run = relationship("ClusteringRun", back_populates="clusters")


class MmpbsaRun(Base):
    """
    Thermodynamic binding free energy evaluation across trajectory replicates.
    Stores independent sampling interval (tau_corr) and overall/Boltzmann energies.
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
    path_csv = Column(String, nullable=False)  # Consolidated samples CSV
    delta_g_overall_mean = Column(Float, nullable=False)
    delta_g_overall_sem = Column(Float, nullable=False)
    delta_g_boltzmann_total = Column(
        Float, nullable=True
    )  # Boltzmann weighted across clusters
    created_at = Column(
        DateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    system = relationship("System", back_populates="mmpbsa_runs")


class DockingRun(Base):
    """
    Analytical record of a docking or redocking campaign.
    Decouples exploratory pose generation from physical MD System instantiation.
    """

    __tablename__ = "docking_runs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String, unique=True, index=True, nullable=False)
    mode = Column(String(32), nullable=False)  # 'self' or 'matrix'
    created_at = Column(
        DateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    docked_poses = relationship(
        "DockedPose", back_populates="docking_run", cascade="all, delete-orphan"
    )


class DockedPose(Base):
    """
    Individual 3D binding mode (1..16) generated by a docking engine (Glide or GNINA)
    for a specific SubstanceState inside a ReceptorFrame.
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
    engine = Column(String(16), nullable=False)  # 'glide' or 'gnina'
    mode_index = Column(Integer, nullable=False)  # 1-based mode rank (1..16)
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

FORBIDDEN_SCRATCH_TOKENS: Final[tuple[str, ...]] = (
    "/work/",
    ".nextflow",
    "/tmp/",
    "slurm_tmp",
    "nfs_scratch",
    "nxf.",
)


def _validate_non_scratch_path(
    target: OrmEntity,
    value: str | None,
    _oldvalue: str | None,
    initiator: Event,
) -> None:
    """
    Absolute barrier between ephemeral Nextflow/Slurm scratch and permanent DB records.
    Triggers fatal exception on any attempt to persist intermediate work directories.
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


# Attach strict validator to ALL file-referencing attributes across the entire schema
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


FRAMEWORK_DIR: Final[Path] = Path(__file__).resolve().parent.parent.parent


def _migrate_schema(engine: Engine) -> None:
    """
    Deterministically updates existing SQLite tables to match the latest 3NF ORM model.
    Runs idempotently on database initialization within an atomic transaction.
    """
    with engine.begin() as conn:
        cursor = conn.exec_driver_sql("PRAGMA table_info(receptor_frames)")
        existing_cols = {row[1] for row in cursor.fetchall()}
        if existing_cols:
            new_columns = [
                (
                    "source_trajectory_id",
                    "INTEGER REFERENCES trajectories(id) ON DELETE SET NULL",
                ),
                ("feature_group", "VARCHAR(64)"),
                ("align_group", "VARCHAR(64)"),
                ("dim_reduction_method", "VARCHAR(16)"),
                ("cluster_rank", "INTEGER"),
                ("population", "FLOAT"),
                ("compactness_spread", "FLOAT"),
            ]
            for col_name, col_def in new_columns:
                if col_name not in existing_cols:
                    conn.exec_driver_sql(
                        f"ALTER TABLE receptor_frames ADD COLUMN {col_name} {col_def}"
                    )

        cursor_sys = conn.exec_driver_sql("PRAGMA table_info(systems)")
        existing_sys_cols = {row[1] for row in cursor_sys.fetchall()}
        if existing_sys_cols and "path_dry_prmtop" not in existing_sys_cols:
            conn.exec_driver_sql(
                "ALTER TABLE systems ADD COLUMN path_dry_prmtop VARCHAR"
            )

        cursor_st = conn.exec_driver_sql("PRAGMA table_info(substance_states)")
        existing_st_cols = {row[1] for row in cursor_st.fetchall()}
        if existing_st_cols:
            if "forcefield" not in existing_st_cols:
                conn.exec_driver_sql(
                    "ALTER TABLE substance_states ADD COLUMN forcefield VARCHAR(32)"
                )
            if "charge_method" not in existing_st_cols:
                conn.exec_driver_sql(
                    "ALTER TABLE substance_states ADD COLUMN charge_method VARCHAR(32)"
                )

            rows_to_backfill = conn.exec_driver_sql(
                "SELECT id, path_frcmod FROM substance_states "
                "WHERE state = 'ready' AND path_frcmod IS NOT NULL "
                "AND (forcefield IS NULL OR charge_method IS NULL)"
            ).fetchall()
            for st_id, frcmod_path_str in rows_to_backfill:
                frc_p = Path(str(frcmod_path_str))
                if not frc_p.exists():
                    continue
                header_line = (
                    frc_p.read_text(encoding="utf-8", errors="ignore")
                    .splitlines()[0]
                    .strip()
                )
                if "OpenFF" in header_line:
                    inferred_ff = (
                        "openff-2.3.0"
                        if "2.3.0" in header_line
                        else (
                            "openff-2.2.1"
                            if "2.2.1" in header_line
                            else "openff-2.1.0"
                        )
                    )
                    if "Method: RESP" in header_line:
                        inferred_m = "resp"
                    elif "Method: ASHGC" in header_line:
                        inferred_m = "ashgc"
                    else:
                        inferred_m = "bcc"
                else:
                    inferred_ff = "gaff2"
                    has_resp_artifact = any(
                        (frc_p.parent / fname).exists()
                        for fname in os.listdir(frc_p.parent)
                        if fname.endswith(("_opt.sdf", "_charges.crg"))
                    )
                    inferred_m = "resp" if has_resp_artifact else "bcc"

                conn.exec_driver_sql(
                    "UPDATE substance_states SET forcefield = ?, charge_method = ? WHERE id = ?",
                    (inferred_ff, inferred_m, int(st_id)),
                )

    # Idempotently instantiate newly declared 3NF analytical tables
    Base.metadata.create_all(
        engine,
        tables=[
            ClusteringRun.__table__,
            TrajectoryCluster.__table__,
            MmpbsaRun.__table__,
            DockingRun.__table__,
            DockedPose.__table__,
        ],
    )

    with engine.begin() as conn:
        cursor_c = conn.exec_driver_sql("PRAGMA table_info(clustering_runs)")
        existing_c_cols = {row[1] for row in cursor_c.fetchall()}
        if existing_c_cols:
            if "start_ns" not in existing_c_cols:
                conn.exec_driver_sql(
                    "ALTER TABLE clustering_runs ADD COLUMN start_ns FLOAT DEFAULT 1.0"
                )
            if "sample_interval_ps" not in existing_c_cols:
                conn.exec_driver_sql(
                    "ALTER TABLE clustering_runs ADD COLUMN sample_interval_ps FLOAT DEFAULT 500.0"
                )

        cursor_dp = conn.exec_driver_sql("PRAGMA table_info(docked_poses)")
        dp_cols = {row[1]: row[3] for row in cursor_dp.fetchall()}
        if "substance_state_id" in dp_cols and dp_cols["substance_state_id"] == 1:
            conn.exec_driver_sql("DROP TABLE docked_poses")
            DockedPose.__table__.create(bind=conn)
        elif "mol_block" in dp_cols:
            conn.exec_driver_sql("ALTER TABLE docked_poses DROP COLUMN mol_block")
        if dp_cols:
            conn.exec_driver_sql(
                "UPDATE docked_poses SET substance_state_id = NULL WHERE substance_state_id IN ("
                "SELECT id FROM substance_states WHERE state = 'raw' AND id NOT IN ("
                "SELECT substance_state_id FROM poses WHERE substance_state_id IS NOT NULL))"
            )
            conn.exec_driver_sql(
                "DELETE FROM substance_states WHERE state = 'raw' AND id NOT IN ("
                "SELECT substance_state_id FROM poses WHERE substance_state_id IS NOT NULL)"
            )


def get_session() -> Session:
    """
    Returns an active SQLAlchemy session for an existing project database.
    Strict Fail-Fast law: crashes immediately if sbdd_state.db does not exist.
    Never creates ghost databases on query or execution commands.
    """
    return init_db(db_path=None, create_if_missing=False)


def init_db(db_path: Path | None, create_if_missing: bool) -> Session:
    """
    Initializes SQLite connection to the 3NF database.
    Strictly forbids database operations inside the framework source tree (/shared/sbdd_pipeline).
    Enforces Fail-Fast if the database does not exist on query/execution commands.
    create_if_missing=True is strictly permitted only during 'sbdd init'.
    """
    if db_path is None:
        db_path = Path.cwd() / "sbdd_state.db"
    else:
        db_path = Path(db_path).resolve()

    # 1. Absolute barrier: Framework source repository is an immutable monolith
    if db_path.parent.resolve() == FRAMEWORK_DIR.resolve():
        raise PermissionError(
            f"FATAL: Attempted to create or access database inside pipeline codebase: {db_path}!\n"
            f"The framework repository at {FRAMEWORK_DIR} is an immutable monolith. "
            f"All SBDD projects must be initialized and executed in dedicated project directories (e.g. /shared/<project_name>)."
        )

    # 2. Fail-Fast: Refuse to silently spawn ghost databases on read/run commands
    if not create_if_missing and not db_path.exists():
        raise FileNotFoundError(
            f"FATAL: Project database not found at {db_path}!\n"
            f"Current working directory '{Path.cwd()}' is not an initialized SBDD project. "
            f"Run 'sbdd init' to initialize a project workspace first."
        )

    engine = create_engine(f"sqlite:///{db_path}")
    if create_if_missing:
        Base.metadata.create_all(engine)

    # 3. Transparently apply schema evolution migrations for existing project databases
    _migrate_schema(engine)

    SessionLocal = sessionmaker(
        autocommit=False, autoflush=False, expire_on_commit=False, bind=engine
    )
    return SessionLocal()
