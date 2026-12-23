"""Host-side EngineAdapter plugin for GPU-accelerated Uni-Dock docking."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from rdkit import Chem
import sys
from typing import Final, Literal
from pydantic import BaseModel, ConfigDict, Field

from sbdd.domain.chem.isomorphism import compute_symmetry_rmsd
from sbdd.domain.chem.sdf import read_all_sdf_mols, read_first_sdf_mol
from sbdd.domain.errors import OrchestrationError
from sbdd.orchestration.contracts import (
    CommandSpec,
    DockingPoseRecord,
    DockingPoseSet,
    ResourceSpec,
    StageName,
)
from sbdd.orchestration.registry import EngineAdapter, EngineRegistry

_UNIDOCK_MODULE: Final[str] = "sbdd.engines.docking.unidock"
_DEFAULT_DOCKING_TIMEOUT_S: Final[int] = 14400


class UniDockTaskConfig(BaseModel):
    """Typed Pydantic v2 configuration for GPU Uni-Dock sampling."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    search_mode: Literal["fast", "balance", "detail"] = "detail"
    scoring: Literal["vina", "vinardo", "ad4"] = "vina"
    refine_step: int = Field(default=5, ge=1, le=50)
    num_modes: int = Field(default=16, ge=1, le=50)
    energy_range: float = Field(default=5.0, gt=0.0, le=20.0)
    epik_penalties: bool = True
    autobox_add: float = Field(default=4.0, ge=0.0, le=25.0)
    seed: int = Field(default=42, ge=0)
    box_dims: tuple[float, float, float] | None = None
    out_sdf: str = "docked_poses.sdf"
    out_log: str = "unidock.log"


def _require_input(staged_inputs: dict[str, Path], key: str, engine: str) -> Path:
    if key not in staged_inputs:
        raise OrchestrationError(
            f"Engine {engine!r} missing required staged input {key!r}; "
            f"available: {sorted(staged_inputs)}"
        )
    return staged_inputs[key]


def _require_output_file(work_dir: Path, rel_name: str, engine: str) -> Path:
    candidate = (work_dir / rel_name).resolve()
    if not candidate.is_file() or candidate.stat().st_size == 0:
        raise OrchestrationError(
            f"Engine {engine!r} failed to produce required non-empty output {rel_name!r} in {work_dir}."
        )
    return candidate


def _extract_pose_vina_affinity(mol_props: dict[str, str], pose_idx: int) -> float:
    raw = mol_props.get("unidock_vina_score")
    if raw is None or not raw.strip():
        raise OrchestrationError(
            f"Docked pose #{pose_idx} is missing required 'unidock_vina_score' property."
        )
    val = float(raw.strip())
    if not math.isfinite(val):
        raise OrchestrationError(
            f"Docked pose #{pose_idx} has non-finite 'unidock_vina_score': {raw!r}."
        )
    return val


def build_docking_pose_set_with_order(
    docked_sdf: Path,
    *,
    receptor_frame_name: str,
    substance_inchikey: str,
    param_hash: str,
    artifact_key: str,
    reference_ligand_sdf: Path | None = None,
    pose_mols: Sequence[Chem.Mol] | None = None,
) -> tuple[DockingPoseSet, tuple[int, ...]]:
    """
    Constructs a canonical `DockingPoseSet` sorted by ascending physical energy and returns
    the matching tuple of 0-based original SDF indices so callers can map per-pose metadata
    (such as microstate hashes) without re-parsing the SDF.
    """
    loaded_mols = (
        list(pose_mols)
        if pose_mols is not None
        else read_all_sdf_mols(docked_sdf, sanitize=False)
    )
    ref_mol = (
        read_first_sdf_mol(reference_ligand_sdf, sanitize=False)
        if reference_ligand_sdf is not None
        else None
    )

    scored_rows: list[tuple[float, float | None, int]] = []
    for orig_idx, mol in enumerate(loaded_mols):
        props = {name: mol.GetProp(name) for name in mol.GetPropNames()}
        affinity = _extract_pose_vina_affinity(props, orig_idx + 1)
        insitu_rmsd: float | None = None
        if ref_mol is not None:
            insitu_rmsd = round(compute_symmetry_rmsd(ref_mol, mol), 3)
        scored_rows.append((affinity, insitu_rmsd, orig_idx))

    scored_rows.sort(key=lambda item: (item[0], item[2]))
    records = tuple(
        DockingPoseRecord(
            mode_index=rank_idx,
            vina_affinity=affinity,
            insitu_rmsd=rmsd_val,
            artifact_key=artifact_key,
        )
        for rank_idx, (affinity, rmsd_val, _) in enumerate(scored_rows, start=1)
    )
    sorted_indices = tuple(orig_idx for _, _, orig_idx in scored_rows)
    pose_set = DockingPoseSet(
        receptor_frame_name=receptor_frame_name,
        substance_inchikey=substance_inchikey,
        engine="unidock",
        param_hash=param_hash,
        poses=records,
    )
    return pose_set, sorted_indices


def build_docking_pose_set(
    docked_sdf: Path,
    *,
    receptor_frame_name: str,
    substance_inchikey: str,
    param_hash: str,
    artifact_key: str,
    reference_ligand_sdf: Path | None = None,
) -> DockingPoseSet:
    """
    Constructs a canonical `DockingPoseSet` convergence DTO from a Uni-Dock output SDF,
    strictly sorted by ascending physical energy (`vina_affinity`) and optionally annotated
    with exact automorphism-aware in-situ heavy-atom RMSD against a reference pose.
    """
    pose_set, _ = build_docking_pose_set_with_order(
        docked_sdf,
        receptor_frame_name=receptor_frame_name,
        substance_inchikey=substance_inchikey,
        param_hash=param_hash,
        artifact_key=artifact_key,
        reference_ligand_sdf=reference_ligand_sdf,
    )
    return pose_set


class UniDockAdapter(EngineAdapter):
    """Adapter executing GPU-accelerated Uni-Dock via `python -m sbdd.engines.docking.unidock`."""

    def __init__(
        self,
        *,
        python_bin: str | None = None,
        unidock_bin: str = "unidock",
    ) -> None:
        resolved_python = (
            python_bin.strip() if python_bin is not None else sys.executable
        )
        if not resolved_python:
            raise OrchestrationError("python_bin must be a non-empty executable path.")
        if not unidock_bin.strip():
            raise OrchestrationError("unidock_bin must be a non-empty executable name or path.")
        self._python_bin = resolved_python
        self._unidock_bin = unidock_bin.strip()

    @property
    def stage(self) -> StageName:
        return "docking"

    @property
    def engine_name(self) -> str:
        return "unidock"

    def config_schema(self) -> type[BaseModel]:
        return UniDockTaskConfig

    def default_resources(self) -> ResourceSpec:
        return ResourceSpec(cpus=4, mem_gb=8, gpus=1, walltime_minutes=120)

    def build_command(
        self,
        staged_inputs: dict[str, Path],
        work_dir: Path,
        config: BaseModel,
    ) -> CommandSpec:
        del work_dir
        cfg = UniDockTaskConfig.model_validate(config.model_dump())
        receptor = _require_input(staged_inputs, "receptor", self.engine_name)
        ligand = _require_input(staged_inputs, "ligand", self.engine_name)
        ref_ligand = _require_input(staged_inputs, "ref_ligand", self.engine_name)

        argv = (
            self._python_bin,
            "-m",
            _UNIDOCK_MODULE,
            "--receptor",
            str(receptor),
            "--ligand",
            str(ligand),
            "--ref_ligand",
            str(ref_ligand),
            "--search_mode",
            cfg.search_mode,
            "--scoring",
            cfg.scoring,
            "--refine_step",
            str(cfg.refine_step),
            "--num_modes",
            str(cfg.num_modes),
            "--energy_range",
            str(cfg.energy_range),
            "--epik_penalties",
            "true" if cfg.epik_penalties else "false",
            "--autobox_add",
            str(cfg.autobox_add),
            "--seed",
            str(cfg.seed),
            "--out_sdf",
            cfg.out_sdf,
            "--out_log",
            cfg.out_log,
            "--unidock_bin",
            self._unidock_bin,
            *(
                (
                    "--box_dims",
                    f"{cfg.box_dims[0]},{cfg.box_dims[1]},{cfg.box_dims[2]}",
                )
                if cfg.box_dims is not None
                else ()
            ),
        )
        return CommandSpec(
            argv=argv,
            timeout_seconds=_DEFAULT_DOCKING_TIMEOUT_S,
            resources=self.default_resources(),
        )

    def collect_outputs(
        self,
        work_dir: Path,
        output_prefix: str,
    ) -> tuple[dict[str, Path], dict[str, float | int | str | bool]]:
        del output_prefix
        out_sdf = _require_output_file(work_dir, "docked_poses.sdf", self.engine_name)
        out_log = _require_output_file(work_dir, "unidock.log", self.engine_name)

        pose_mols = read_all_sdf_mols(out_sdf, sanitize=False)
        affinities = [
            _extract_pose_vina_affinity(
                {name: mol.GetProp(name) for name in mol.GetPropNames()}, idx
            )
            for idx, mol in enumerate(pose_mols, start=1)
        ]
        if not affinities:
            raise OrchestrationError(
                f"Engine {self.engine_name!r} produced zero docked poses in {out_sdf}."
            )

        return (
            {"docked_sdf": out_sdf, "unidock_log": out_log},
            {
                "pose_count": len(affinities),
                "best_vina_affinity": round(min(affinities), 3),
            },
        )


def register_docking_adapters(
    registry: EngineRegistry,
    *,
    python_bin: str | None = None,
    unidock_bin: str = "unidock",
) -> None:
    """Registers the canonical Uni-Dock adapter in an EngineRegistry."""
    registry.register(UniDockAdapter(python_bin=python_bin, unidock_bin=unidock_bin))
