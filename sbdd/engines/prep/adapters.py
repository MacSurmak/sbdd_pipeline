"""Host-side EngineAdapter plugins for Schrödinger PrepWizard, LigPrep, Epik, PPM 3.0, TransferHeterogens, and Prime MM-GBSA."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Final, Literal, TypeAlias
from pydantic import BaseModel, ConfigDict, Field

from sbdd.config.pipeline import ToolRuntimeConfig
from sbdd.domain.errors import OrchestrationError
from sbdd.orchestration.contracts import CommandSpec, ResourceSpec, StageName
from sbdd.orchestration.registry import EngineAdapter, EngineRegistry

_DEFAULT_TOOLS: Final[ToolRuntimeConfig] = ToolRuntimeConfig()
DEFAULT_SCHRODINGER_BIN: Final[str] = _DEFAULT_TOOLS.schrodinger_bin
DEFAULT_IMMERS_BIN: Final[str] = _DEFAULT_TOOLS.immers_bin
_SCRIPTS_DIR: Final[Path] = Path(__file__).resolve().parent / "scripts"
_REPO_ROOT: Final[Path] = Path(__file__).resolve().parent.parent.parent.parent
_DEFAULT_PREP_TIMEOUT_S: Final[int] = 14400


def _build_schrodinger_env() -> dict[str, str]:
    """Injects repository root into PYTHONPATH for isolated Apptainer Python scripts."""
    repo_str = str(_REPO_ROOT)
    if "PYTHONPATH" in os.environ and os.environ["PYTHONPATH"].strip():
        existing = os.environ["PYTHONPATH"].strip()
        parts = existing.split(os.pathsep)
        if repo_str not in parts:
            return {"PYTHONPATH": f"{repo_str}{os.pathsep}{existing}"}
        return {"PYTHONPATH": existing}
    return {"PYTHONPATH": repo_str}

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
    keep_waters_within_angstrom: float = Field(default=5.0, ge=0.0, le=20.0)
    out_complex_mae: str = "complex.mae"
    out_pure_protein: str = ""
    out_mae: str = "prepared.mae"
    out_dir: str = "heterogens"
    mapped_dir: str = "mapped"
    output: str = "membrane_complex.mae"
    out_receptor_mae: str = "receptor.mae"
    out_receptor_pdb: str = "receptor.pdb"
    out_holo_pv: str = ""
    out_manifest: str = "extracted_poses.json"
    out_receipt: str = "prep_poses_receipt.tsv"


class LigPrepTaskConfig(BaseModel):
    """Typed Pydantic v2 configuration for batch Schrödinger LigPrep (`-g -epik`)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    outdir: str = "."
    out_receipt: str = "batch_prep_receipt.tsv"
    target_ph: float = Field(default=7.4, ge=0.0, le=14.0)
    ph_tolerance: float = Field(default=2.0, ge=0.0, le=7.0)
    ff_version: int = Field(default=16, ge=14, le=16)
    max_states: int = Field(default=8, ge=1, le=64)


class EpikStatesTaskConfig(BaseModel):
    """Typed Pydantic v2 configuration for deterministic aqueous Epik enumeration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    outdir: str = "."
    out_receipt: str = "epik_states_receipt.tsv"
    target_ph: float = Field(default=7.4, ge=0.0, le=14.0)
    ph_tolerance: float = Field(default=2.0, ge=0.0, le=7.0)
    max_states: int = Field(default=16, ge=1, le=64)


class TransferHeterogensTaskConfig(BaseModel):
    """Typed Pydantic v2 configuration for 3D coordinate transfer onto Epik microstates."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    out_dir: str = "mapped"


class PpmImmersTaskConfig(BaseModel):
    """Typed Pydantic v2 configuration for PPM 3.0 planar membrane orientation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    membrane_type: str = Field(default="plasma_mammal", min_length=1)
    membrane_topo: Literal["in", "out"] = "in"
    membrane_chains: str = Field(default="A", min_length=1)
    out_id: str = Field(default="ppm", min_length=1)


class PrimeMmgbsaTaskConfig(BaseModel):
    """Typed Pydantic v2 configuration for Schrödinger Prime MM-GBSA evaluation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    job_type: Literal["REAL_MIN", "ENERGY", "MIN"] = "REAL_MIN"
    job_id: str = Field(default="prime", min_length=1)
    membrane: bool = False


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


def _collect_prefixed_sdfs(
    target_dir: Path,
    prefix: str,
) -> dict[str, Path]:
    if not target_dir.is_dir():
        return {}
    collected: dict[str, Path] = {}
    for entry in sorted(target_dir.iterdir(), key=lambda p: p.name):
        if (
            entry.is_file()
            and entry.stat().st_size > 0
            and entry.name.startswith(prefix)
            and entry.suffix == ".sdf"
        ):
            collected[entry.stem] = entry.resolve()
    return collected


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
                raw_p = Path(token)
                candidate = raw_p.resolve() if raw_p.is_absolute() else (work_dir / raw_p).resolve()
                if not candidate.is_file() or candidate.stat().st_size == 0:
                    raise OrchestrationError(
                        f"Engine {engine!r} receipt references missing/empty file {token!r}."
                    )
                count += 1
                ext_tag = candidate.suffix.lstrip(".").lower()
                out_key = f"state_{idx:04d}_{candidate.stem}_{ext_tag}"
                if out_key in outputs:
                    raise OrchestrationError(
                        f"Engine {engine!r} receipt produced duplicate output key {out_key!r}."
                    )
                outputs[out_key] = candidate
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
            spec_path = _require_input(staged_inputs, "poses_spec_json", self.engine_name)
            has_mapped_inputs = any(k.startswith("mapped_het_") for k in staged_inputs)
            resolved_mapped_dir = (
                str(spec_path.parent) if has_mapped_inputs else cfg.mapped_dir
            )
            args = [
                "--complex_mae",
                str(_require_input(staged_inputs, "complex_mae", self.engine_name)),
                "--poses_spec_json",
                str(spec_path),
                "--mapped_dir",
                resolved_mapped_dir,
                "--out_mae",
                cfg.out_mae,
                "--target_ph",
                str(cfg.target_ph),
                "--min_rmsd",
                str(cfg.min_rmsd),
            ]
            args.extend(["--keep_waters_within_angstrom", str(cfg.keep_waters_within_angstrom)])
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
        split_args = [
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
        if cfg.out_holo_pv:
            split_args.extend(["--out_holo_pv", cfg.out_holo_pv])
        return split_args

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
            env_overrides=_build_schrodinger_env(),
            timeout_seconds=_DEFAULT_PREP_TIMEOUT_S,
            resources=self.default_resources(),
        )

    def _collect_split_outputs(
        self, work_dir: Path, manifest_path: Path
    ) -> tuple[dict[str, Path], dict[str, float | int | str | bool]]:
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
        holo_pv = work_dir / "holo_pv.maegz"
        if holo_pv.is_file() and holo_pv.stat().st_size > 0:
            outputs["holo_pv"] = holo_pv.resolve()

        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        pose_count = 0
        if isinstance(manifest_data, list):
            for entry in manifest_data:
                if isinstance(entry, dict):
                    pose_name = str(entry.get("pose_name", "")).strip()
                    for field_key in ("sdf", "mae"):
                        rel = entry.get(field_key)
                        if isinstance(rel, str) and rel.strip():
                            pose_file = _require_output_file(
                                work_dir, rel.strip(), self.engine_name
                            )
                            pose_count += 1
                            out_key = (
                                f"pose_{pose_name}_{field_key}"
                                if pose_name
                                else f"pose_{pose_count:03d}_{field_key}"
                            )
                            outputs[out_key] = pose_file
        return outputs, {"extracted_pose_files": pose_count}

    def collect_outputs(
        self,
        work_dir: Path,
        output_prefix: str,
    ) -> tuple[dict[str, Path], dict[str, float | int | str | bool]]:
        del output_prefix
        manifest_path = work_dir / "extracted_poses.json"
        if manifest_path.is_file():
            return self._collect_split_outputs(work_dir, manifest_path)

        het_outputs = _collect_prefixed_sdfs(work_dir / "heterogens", "raw_het_")
        if het_outputs:
            return het_outputs, {"extracted_heterogens": len(het_outputs)}

        for single_key, fname in (
            ("prepared_mae", "prepared.mae"),
            ("complex_mae", "complex.mae"),
            ("membrane_complex_mae", "membrane_complex.mae"),
        ):
            candidate = work_dir / fname
            if candidate.is_file() and candidate.stat().st_size > 0:
                outputs: dict[str, Path] = {single_key: candidate.resolve()}
                pure_prot = work_dir / "pure_protein.pdb"
                if single_key == "complex_mae" and pure_prot.is_file() and pure_prot.stat().st_size > 0:
                    outputs["pure_protein_pdb"] = pure_prot.resolve()
                return outputs, {"output_files": len(outputs)}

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
            env_overrides=_build_schrodinger_env(),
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
            env_overrides=_build_schrodinger_env(),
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


class TransferHeterogensAdapter(EngineAdapter):
    """Conda adapter transferring crystal 3D coordinates onto canonical Epik microstates."""

    def __init__(self, *, python_bin: str = sys.executable) -> None:
        if not python_bin.strip():
            raise OrchestrationError("python_bin must be a non-empty executable path.")
        self._python_bin = python_bin.strip()

    @property
    def stage(self) -> StageName:
        return "prep"

    @property
    def engine_name(self) -> str:
        return "transfer_heterogens"

    def config_schema(self) -> type[BaseModel]:
        return TransferHeterogensTaskConfig

    def default_resources(self) -> ResourceSpec:
        return ResourceSpec(cpus=1, mem_gb=4, walltime_minutes=30)

    def build_command(
        self,
        staged_inputs: dict[str, Path],
        work_dir: Path,
        config: BaseModel,
    ) -> CommandSpec:
        del work_dir
        cfg = TransferHeterogensTaskConfig.model_validate(config.model_dump())
        spec_json = _require_input(staged_inputs, "poses_spec_json", self.engine_name)
        state_sdfs = [
            str(path)
            for key, path in sorted(staged_inputs.items())
            if key.startswith("state_sdf_")
        ]
        argv: list[str] = [
            self._python_bin,
            "-m",
            "sbdd.engines.prep.scripts.transfer_heterogens",
            "--poses_spec_json",
            str(spec_json),
            "--raw_dir",
            str(spec_json.parent),
            "--out_dir",
            cfg.out_dir,
        ]
        if state_sdfs:
            argv.extend(["--state_sdfs", *state_sdfs])
        return CommandSpec(
            argv=tuple(argv),
            timeout_seconds=1800,
            resources=self.default_resources(),
        )

    def collect_outputs(
        self,
        work_dir: Path,
        output_prefix: str,
    ) -> tuple[dict[str, Path], dict[str, float | int | str | bool]]:
        del output_prefix
        mapped = _collect_prefixed_sdfs(work_dir / "mapped", "mapped_het_")
        if not mapped:
            raise OrchestrationError(
                f"Engine {self.engine_name!r} produced zero mapped_het_*.sdf files in {work_dir / 'mapped'}."
            )
        return mapped, {"mapped_heterogens": len(mapped)}


class PpmImmersAdapter(EngineAdapter):
    """Adapter executing PPM 3.0 planar membrane orientation (`immers`)."""

    def __init__(
        self,
        *,
        immers_bin: str = DEFAULT_IMMERS_BIN,
        python_bin: str = sys.executable,
    ) -> None:
        if not immers_bin.strip():
            raise OrchestrationError("immers_bin must be a non-empty path or name.")
        if not python_bin.strip():
            raise OrchestrationError("python_bin must be a non-empty executable path.")
        self._immers_bin = immers_bin.strip()
        self._python_bin = python_bin.strip()

    @property
    def stage(self) -> StageName:
        return "prep"

    @property
    def engine_name(self) -> str:
        return "ppm_immers"

    def config_schema(self) -> type[BaseModel]:
        return PpmImmersTaskConfig

    def default_resources(self) -> ResourceSpec:
        return ResourceSpec(cpus=2, mem_gb=4, walltime_minutes=60)

    def build_command(
        self,
        staged_inputs: dict[str, Path],
        work_dir: Path,
        config: BaseModel,
    ) -> CommandSpec:
        del work_dir
        cfg = PpmImmersTaskConfig.model_validate(config.model_dump())
        pdb_path = _require_input(staged_inputs, "pure_protein_pdb", self.engine_name)
        argv = (
            self._python_bin,
            "-m",
            "sbdd.engines.prep.scripts.ppm_immers",
            "--pdb",
            str(pdb_path),
            "--membrane_type",
            cfg.membrane_type,
            "--membrane_topo",
            cfg.membrane_topo,
            "--membrane_chains",
            cfg.membrane_chains,
            "--out_id",
            cfg.out_id,
            "--immers_bin",
            self._immers_bin,
        )
        return CommandSpec(
            argv=argv,
            timeout_seconds=3600,
            resources=self.default_resources(),
        )

    def collect_outputs(
        self,
        work_dir: Path,
        output_prefix: str,
    ) -> tuple[dict[str, Path], dict[str, float | int | str | bool]]:
        del output_prefix
        outputs = {
            "oriented_pdb": _require_output_file(work_dir, "ppm_oriented.pdb", self.engine_name),
            "membrane_json": _require_output_file(work_dir, "ppm_membrane.json", self.engine_name),
            "membrane_txt": _require_output_file(work_dir, "ppm_membrane.txt", self.engine_name),
        }
        return outputs, {"output_files": 3}


class PrimeMmgbsaAdapter(EngineAdapter):
    """Adapter executing Schrödinger Prime MM-GBSA evaluation on holo Pose Viewer complexes."""

    def __init__(self, *, schrodinger_bin: str = DEFAULT_SCHRODINGER_BIN) -> None:
        if not schrodinger_bin.strip():
            raise OrchestrationError("schrodinger_bin must be a non-empty path or name.")
        self._schrodinger_bin = schrodinger_bin.strip()
        self._script_path = _SCRIPTS_DIR / "prime_mmgbsa.py"

    @property
    def stage(self) -> StageName:
        return "prep"

    @property
    def engine_name(self) -> str:
        return "prime_mmgbsa"

    def config_schema(self) -> type[BaseModel]:
        return PrimeMmgbsaTaskConfig

    def default_resources(self) -> ResourceSpec:
        return ResourceSpec(cpus=4, mem_gb=12, walltime_minutes=180)

    def build_command(
        self,
        staged_inputs: dict[str, Path],
        work_dir: Path,
        config: BaseModel,
    ) -> CommandSpec:
        del work_dir
        cfg = PrimeMmgbsaTaskConfig.model_validate(config.model_dump())
        pv_path = _require_input(staged_inputs, "holo_pv", self.engine_name)
        argv: list[str] = [
            self._schrodinger_bin,
            "run",
            "python3",
            str(self._script_path),
            "prime_mmgbsa",
            "--pv_maegz",
            str(pv_path),
            "--job_type",
            cfg.job_type,
            "--job_id",
            cfg.job_id,
        ]
        if cfg.membrane:
            argv.append("--membrane")
        return CommandSpec(
            argv=tuple(argv),
            env_overrides=_build_schrodinger_env(),
            timeout_seconds=_DEFAULT_PREP_TIMEOUT_S,
            resources=self.default_resources(),
        )

    def collect_outputs(
        self,
        work_dir: Path,
        output_prefix: str,
    ) -> tuple[dict[str, Path], dict[str, float | int | str | bool]]:
        del output_prefix
        outputs = {
            "mmgbsa_csv": _require_output_file(work_dir, "prime_mmgbsa-out.csv", self.engine_name),
            "mmgbsa_maegz": _require_output_file(
                work_dir, "prime_mmgbsa-out.maegz", self.engine_name
            ),
        }
        return outputs, {"output_files": 2}


def register_prep_adapters(
    registry: EngineRegistry,
    *,
    schrodinger_bin: str = DEFAULT_SCHRODINGER_BIN,
    immers_bin: str = DEFAULT_IMMERS_BIN,
    python_bin: str = sys.executable,
) -> None:
    """Registers all 6 preparation EngineAdapters in an EngineRegistry."""
    registry.register(PrepWizardAdapter(schrodinger_bin=schrodinger_bin))
    registry.register(LigPrepAdapter(schrodinger_bin=schrodinger_bin))
    registry.register(EpikStatesAdapter(schrodinger_bin=schrodinger_bin))
    registry.register(TransferHeterogensAdapter(python_bin=python_bin))
    registry.register(PpmImmersAdapter(immers_bin=immers_bin, python_bin=python_bin))
    registry.register(PrimeMmgbsaAdapter(schrodinger_bin=schrodinger_bin))
