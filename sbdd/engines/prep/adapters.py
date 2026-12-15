"""Host-side EngineAdapter plugins for Schrödinger PrepWizard, LigPrep, and Epik."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Final, Literal, TypeAlias
from pydantic import BaseModel, ConfigDict, Field

from sbdd.domain.errors import OrchestrationError
from sbdd.orchestration.contracts import CommandSpec, ResourceSpec, StageName
from sbdd.orchestration.registry import EngineAdapter, EngineRegistry

DEFAULT_SCHRODINGER_BIN: Final[str] = "/opt/containers/bin/schrodinger"
_SCRIPTS_DIR: Final[Path] = Path(__file__).resolve().parent / "scripts"
_DEFAULT_PREP_TIMEOUT_S: Final[int] = 14400

PrepWizardSubcommand: TypeAlias = Literal[
    "extract_complex",
    "orient_complex",
    "extract_heterogens",
    "prepwizard",
    "apply_membrane",
    "split_prepared",
]


class PrepWizardTaskConfig(BaseModel):
    """Typed Pydantic v2 configuration for Schrödinger PrepWizard subcommands."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    subcommand: PrepWizardSubcommand = "prepwizard"
    frame_index: int = Field(default=1, ge=1)
    target_ph: float = Field(default=7.4, ge=0.0, le=14.0)
    min_rmsd: float = Field(default=0.3, ge=0.0, le=5.0)
    cap_termini: bool = False
    out_complex_mae: str = "complex.mae"
    out_pure_protein: str = ""
    out_mae: str = "prepared.mae"
    out_dir: str = "heterogens"
    mapped_dir: str = "mapped"
    output: str = "membrane_complex.mae"
    out_receptor_mae: str = "receptor.mae"
    out_receptor_pdb: str = "receptor.pdb"
    out_manifest: str = "extracted_poses.json"
    out_receipt: str = "prep_poses_receipt.tsv"


class LigPrepTaskConfig(BaseModel):
    """Typed Pydantic v2 configuration for batch Schrödinger LigPrep (`-g -epik`)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    outdir: str = "prepared_sdfs"
    out_receipt: str = "batch_prep_receipt.tsv"
    target_ph: float = Field(default=7.4, ge=0.0, le=14.0)
    ph_tolerance: float = Field(default=2.0, ge=0.0, le=7.0)
    ff_version: int = Field(default=16, ge=14, le=16)
    max_states: int = Field(default=8, ge=1, le=64)


class EpikStatesTaskConfig(BaseModel):
    """Typed Pydantic v2 configuration for deterministic aqueous Epik enumeration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    outdir: str = "epik_sdfs"
    out_receipt: str = "epik_states_receipt.tsv"
    target_ph: float = Field(default=7.4, ge=0.0, le=14.0)
    ph_tolerance: float = Field(default=2.0, ge=0.0, le=7.0)
    max_states: int = Field(default=16, ge=1, le=64)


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


def _collect_tsv_referenced_files(
    work_dir: Path,
    receipt_path: Path,
    engine: str,
) -> tuple[dict[str, Path], int]:
    """Reads a deterministic TSV receipt and verifies every referenced output file exists."""
    lines = [
        line.strip()
        for line in receipt_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not lines:
        raise OrchestrationError(f"Engine {engine!r} produced empty receipt: {receipt_path}")

    outputs: dict[str, Path] = {"receipt": receipt_path}
    count = 0
    for idx, line in enumerate(lines):
        cols = line.split("\t")
        for token in cols:
            if token.endswith((".sdf", ".mae", ".maegz", ".pdb")):
                candidate = (work_dir / token).resolve()
                if not candidate.is_file() or candidate.stat().st_size == 0:
                    raise OrchestrationError(
                        f"Engine {engine!r} receipt references missing/empty file {token!r}."
                    )
                count += 1
                outputs[f"state_{idx:04d}_{candidate.stem}"] = candidate
    return outputs, count


class PrepWizardAdapter(EngineAdapter):
    """Adapter executing validated Schrödinger PrepWizard subcommands in Apptainer."""

    def __init__(self, *, schrodinger_bin: str = DEFAULT_SCHRODINGER_BIN) -> None:
        if not schrodinger_bin.strip():
            raise OrchestrationError("schrodinger_bin must be a non-empty path or name.")
        self._schrodinger_bin = schrodinger_bin.strip()
        self._script_path = _SCRIPTS_DIR / "prepwizard.py"

    @property
    def stage(self) -> StageName:
        return "prep"

    @property
    def engine_name(self) -> str:
        return "prepwizard"

    def config_schema(self) -> type[BaseModel]:
        return PrepWizardTaskConfig

    def default_resources(self) -> ResourceSpec:
        return ResourceSpec(cpus=2, mem_gb=8, walltime_minutes=120)

    def _subcommand_args(
        self, staged_inputs: dict[str, Path], cfg: PrepWizardTaskConfig
    ) -> list[str]:
        if cfg.subcommand == "extract_complex":
            args = [
                "--input",
                str(_require_input(staged_inputs, "input_structure", self.engine_name)),
                "--frame_index",
                str(cfg.frame_index),
                "--out_complex_mae",
                cfg.out_complex_mae,
            ]
            if cfg.out_pure_protein:
                args.extend(["--out_pure_protein", cfg.out_pure_protein])
            return args
        if cfg.subcommand == "orient_complex":
            return [
                "--raw_protein",
                str(_require_input(staged_inputs, "raw_protein", self.engine_name)),
                "--oriented_protein",
                str(_require_input(staged_inputs, "oriented_protein", self.engine_name)),
                "--complex_mae",
                str(_require_input(staged_inputs, "complex_mae", self.engine_name)),
                "--out_complex_mae",
                cfg.out_complex_mae,
            ]
        if cfg.subcommand == "extract_heterogens":
            return [
                "--complex_mae",
                str(_require_input(staged_inputs, "complex_mae", self.engine_name)),
                "--poses_spec_json",
                str(_require_input(staged_inputs, "poses_spec_json", self.engine_name)),
                "--out_dir",
                cfg.out_dir,
            ]
        if cfg.subcommand == "prepwizard":
            args = [
                "--complex_mae",
                str(_require_input(staged_inputs, "complex_mae", self.engine_name)),
                "--poses_spec_json",
                str(_require_input(staged_inputs, "poses_spec_json", self.engine_name)),
                "--mapped_dir",
                cfg.mapped_dir,
                "--out_mae",
                cfg.out_mae,
                "--target_ph",
                str(cfg.target_ph),
                "--min_rmsd",
                str(cfg.min_rmsd),
            ]
            if cfg.cap_termini:
                args.append("--cap_termini")
            return args
        if cfg.subcommand == "apply_membrane":
            return [
                "--input",
                str(_require_input(staged_inputs, "complex_mae", self.engine_name)),
                "--info",
                str(_require_input(staged_inputs, "membrane_info", self.engine_name)),
                "--output",
                cfg.output,
            ]
        return [
            "--complex_mae",
            str(_require_input(staged_inputs, "complex_mae", self.engine_name)),
            "--poses_spec_json",
            str(_require_input(staged_inputs, "poses_spec_json", self.engine_name)),
            "--out_receptor_mae",
            cfg.out_receptor_mae,
            "--out_receptor_pdb",
            cfg.out_receptor_pdb,
            "--out_manifest",
            cfg.out_manifest,
            "--out_receipt",
            cfg.out_receipt,
        ]

    def build_command(
        self,
        staged_inputs: dict[str, Path],
        work_dir: Path,
        config: BaseModel,
    ) -> CommandSpec:
        del work_dir
        cfg = PrepWizardTaskConfig.model_validate(config.model_dump())
        argv = (
            self._schrodinger_bin,
            "run",
            "python3",
            str(self._script_path),
            cfg.subcommand,
            *self._subcommand_args(staged_inputs, cfg),
        )
        return CommandSpec(
            argv=argv,
            timeout_seconds=_DEFAULT_PREP_TIMEOUT_S,
            resources=self.default_resources(),
        )

    def collect_outputs(
        self,
        work_dir: Path,
        output_prefix: str,
    ) -> tuple[dict[str, Path], dict[str, float | int | str | bool]]:
        del output_prefix
        manifest_path = work_dir / "extracted_poses.json"
        if manifest_path.is_file():
            outputs: dict[str, Path] = {
                "receptor_mae": _require_output_file(work_dir, "receptor.mae", self.engine_name),
                "receptor_pdb": _require_output_file(work_dir, "receptor.pdb", self.engine_name),
                "extracted_poses_manifest": _require_output_file(
                    work_dir, "extracted_poses.json", self.engine_name
                ),
                "prep_poses_receipt": _require_output_file(
                    work_dir, "prep_poses_receipt.tsv", self.engine_name
                ),
            }
            manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            pose_count = 0
            if isinstance(manifest_data, list):
                for entry in manifest_data:
                    if isinstance(entry, dict):
                        for field_key in ("sdf", "mae"):
                            rel = entry.get(field_key)
                            if isinstance(rel, str) and rel.strip():
                                pose_file = _require_output_file(work_dir, rel.strip(), self.engine_name)
                                pose_count += 1
                                outputs[f"pose_{pose_count:03d}_{field_key}"] = pose_file
            return outputs, {"extracted_pose_files": pose_count}

        for single_key, fname in (
            ("prepared_mae", "prepared.mae"),
            ("complex_mae", "complex.mae"),
            ("membrane_complex_mae", "membrane_complex.mae"),
        ):
            candidate = work_dir / fname
            if candidate.is_file() and candidate.stat().st_size > 0:
                return {single_key: candidate.resolve()}, {"output_files": 1}

        raise OrchestrationError(
            f"Engine {self.engine_name!r} produced no recognized outputs in {work_dir}."
        )


class LigPrepAdapter(EngineAdapter):
    """Adapter executing batch Schrödinger LigPrep (`-g -epik`) in Apptainer."""

    def __init__(self, *, schrodinger_bin: str = DEFAULT_SCHRODINGER_BIN) -> None:
        if not schrodinger_bin.strip():
            raise OrchestrationError("schrodinger_bin must be a non-empty path or name.")
        self._schrodinger_bin = schrodinger_bin.strip()
        self._script_path = _SCRIPTS_DIR / "ligprep.py"

    @property
    def stage(self) -> StageName:
        return "prep"

    @property
    def engine_name(self) -> str:
        return "ligprep"

    def config_schema(self) -> type[BaseModel]:
        return LigPrepTaskConfig

    def default_resources(self) -> ResourceSpec:
        return ResourceSpec(cpus=2, mem_gb=8, walltime_minutes=180)

    def build_command(
        self,
        staged_inputs: dict[str, Path],
        work_dir: Path,
        config: BaseModel,
    ) -> CommandSpec:
        del work_dir
        cfg = LigPrepTaskConfig.model_validate(config.model_dump())
        spec_json = _require_input(staged_inputs, "spec_json", self.engine_name)
        sdf_inputs = [
            str(path)
            for key, path in sorted(staged_inputs.items())
            if key != "spec_json"
        ]
        if not sdf_inputs:
            raise OrchestrationError(
                f"Engine {self.engine_name!r} requires at least one staged ligand SDF input."
            )
        argv = (
            self._schrodinger_bin,
            "run",
            "python3",
            str(self._script_path),
            "--spec_json",
            str(spec_json),
            "--in_sdfs",
            *sdf_inputs,
            "--outdir",
            cfg.outdir,
            "--out_receipt",
            cfg.out_receipt,
            "--target_ph",
            str(cfg.target_ph),
            "--ph_tolerance",
            str(cfg.ph_tolerance),
            "--ff_version",
            str(cfg.ff_version),
            "--max_states",
            str(cfg.max_states),
        )
        return CommandSpec(
            argv=argv,
            timeout_seconds=_DEFAULT_PREP_TIMEOUT_S,
            resources=self.default_resources(),
        )

    def collect_outputs(
        self,
        work_dir: Path,
        output_prefix: str,
    ) -> tuple[dict[str, Path], dict[str, float | int | str | bool]]:
        del output_prefix
        receipt = _require_output_file(work_dir, "batch_prep_receipt.tsv", self.engine_name)
        outputs, count = _collect_tsv_referenced_files(work_dir, receipt, self.engine_name)
        return outputs, {"prepared_states": count}


class EpikStatesAdapter(EngineAdapter):
    """Adapter executing deterministic aqueous Epik microstate enumeration per Substance."""

    def __init__(self, *, schrodinger_bin: str = DEFAULT_SCHRODINGER_BIN) -> None:
        if not schrodinger_bin.strip():
            raise OrchestrationError("schrodinger_bin must be a non-empty path or name.")
        self._schrodinger_bin = schrodinger_bin.strip()
        self._script_path = _SCRIPTS_DIR / "epik_states.py"

    @property
    def stage(self) -> StageName:
        return "prep"

    @property
    def engine_name(self) -> str:
        return "epik_states"

    def config_schema(self) -> type[BaseModel]:
        return EpikStatesTaskConfig

    def default_resources(self) -> ResourceSpec:
        return ResourceSpec(cpus=1, mem_gb=4, walltime_minutes=60)

    def build_command(
        self,
        staged_inputs: dict[str, Path],
        work_dir: Path,
        config: BaseModel,
    ) -> CommandSpec:
        del work_dir
        cfg = EpikStatesTaskConfig.model_validate(config.model_dump())
        spec_json = _require_input(staged_inputs, "spec_json", self.engine_name)
        argv = (
            self._schrodinger_bin,
            "run",
            "python3",
            str(self._script_path),
            "--spec_json",
            str(spec_json),
            "--outdir",
            cfg.outdir,
            "--out_receipt",
            cfg.out_receipt,
            "--target_ph",
            str(cfg.target_ph),
            "--ph_tolerance",
            str(cfg.ph_tolerance),
            "--max_states",
            str(cfg.max_states),
        )
        return CommandSpec(
            argv=argv,
            timeout_seconds=_DEFAULT_PREP_TIMEOUT_S,
            resources=self.default_resources(),
        )

    def collect_outputs(
        self,
        work_dir: Path,
        output_prefix: str,
    ) -> tuple[dict[str, Path], dict[str, float | int | str | bool]]:
        del output_prefix
        receipt = _require_output_file(work_dir, "epik_states_receipt.tsv", self.engine_name)
        outputs, count = _collect_tsv_referenced_files(work_dir, receipt, self.engine_name)
        return outputs, {"enumerated_states": count}


def register_prep_adapters(
    registry: EngineRegistry,
    *,
    schrodinger_bin: str = DEFAULT_SCHRODINGER_BIN,
) -> None:
    """Registers PrepWizard, LigPrep, and EpikStates adapters in an EngineRegistry."""
    registry.register(PrepWizardAdapter(schrodinger_bin=schrodinger_bin))
    registry.register(LigPrepAdapter(schrodinger_bin=schrodinger_bin))
    registry.register(EpikStatesAdapter(schrodinger_bin=schrodinger_bin))
