#!/usr/bin/env python3
"""
High-throughput GPU docking worker for Uni-Dock.
Executes entirely inside node-local scratch (`$SLURM_TMPDIR`), computes pocket box
bounds via `sbdd.domain.chem.box.compute_autobox_geometry`, prepares flexible ligand
torsion trees via `sbdd.domain.chem.pdbqt`, runs GPU batch sampling, and restores
exact chemical topology and explicit hydrogens via `sbdd.domain.chem.isomorphism`.
"""

import argparse
import logging
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
from typing import Final
from rdkit import Chem

from sbdd.config.pipeline import ToolRuntimeConfig
from sbdd.domain.chem.box import compute_autobox_geometry, parse_box_dims
from sbdd.domain.chem.isomorphism import (
    extract_unidock_energy_from_mol,
    restore_unidock_pdbqt_poses,
    transfer_coordinates_to_template,
)
from sbdd.domain.chem.pdbqt import (
    convert_prepared_mol_to_pdbqt,
    convert_receptor_pdb_to_pdbqt,
)
from sbdd.domain.chem.sdf import extract_mol_title, read_all_sdf_mols
from sbdd.orchestration.runner import resolve_binary, resolve_node_scratch_dir
from sbdd.orchestration.telemetry import (
    TELEMETRY_TASK_ID_ENV,
    NullTelemetrySink,
    default_telemetry_sink,
    sample_hardware,
)

_DEFAULT_CONTAINERS_BIN_DIR: Final[Path] = Path(ToolRuntimeConfig().schrodinger_bin).parent
_LOGGER: Final[logging.Logger] = logging.getLogger(__name__)
_MIN_PDBQT_CHARGE_COL: Final[int] = 76
_MIN_AD4_CHARGE_ABS: Final[float] = 1e-6
_UNIDOCK_TIMEOUT_S: Final[int] = 14400
_PROGRESS_POLL_INTERVAL_S: Final[float] = 1.0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Uni-Dock GPU batch docking worker")
    parser.add_argument("--receptor", required=True)
    parser.add_argument("--ligand", required=True)
    parser.add_argument("--ref_ligand", required=True)
    parser.add_argument(
        "--search_mode", required=True, choices=["fast", "balance", "detail"]
    )
    parser.add_argument("--scoring", required=True, choices=["vina", "vinardo", "ad4"])
    parser.add_argument("--refine_step", type=int, required=True)
    parser.add_argument("--num_modes", type=int, required=True)
    parser.add_argument("--energy_range", type=float, required=True)
    parser.add_argument("--epik_penalties", required=True, choices=["true", "false"])
    parser.add_argument("--autobox_add", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out_sdf", required=True)
    parser.add_argument("--out_log", required=True)
    parser.add_argument("--box_dims", default="")
    parser.add_argument("--unidock_bin", default="unidock")
    return parser.parse_args()


def _validate_ad4_receptor_charges(rec_pdbqt: Path) -> None:
    rec_charges = [
        abs(float(ln[70:76].strip()))
        for ln in rec_pdbqt.read_text(encoding="utf-8", errors="ignore").splitlines()
        if ln.startswith(("ATOM  ", "HETATM"))
        and len(ln) >= _MIN_PDBQT_CHARGE_COL
        and ln[70:76].strip()
    ]
    if not rec_charges or max(rec_charges) < _MIN_AD4_CHARGE_ABS:
        raise ValueError(
            f"FATAL: Uni-Dock scoring='ad4' requires non-zero atomic partial charges on receptor PDBQT ({rec_pdbqt.name}), "
            "but all receptor charges are 0.000! Use scoring='vina' or 'vinardo', or provide a charged AD4 receptor."
        )


def _prepare_ligand_pdbqts(
    lig_path: Path, in_dir: Path
) -> tuple[dict[int, tuple[str, Chem.Mol, Path, int]], list[str]]:
    templates_by_idx: dict[int, tuple[str, Chem.Mol, Path, int]] = {}
    index_paths: list[str] = []

    input_mols = read_all_sdf_mols(lig_path, sanitize=True)
    for idx, tmpl_mol in enumerate(input_mols):
        t_name = extract_mol_title(tmpl_mol)
        if not t_name:
            raise ValueError(f"FATAL: Unnamed molecule at index {idx} in {lig_path}!")

        single_pdbqt = in_dir / f"lig_{idx:05d}.pdbqt"
        n_torsions = convert_prepared_mol_to_pdbqt(tmpl_mol, single_pdbqt)
        templates_by_idx[idx] = (t_name, Chem.Mol(tmpl_mol), single_pdbqt, n_torsions)
        index_paths.append(str(single_pdbqt))
    return templates_by_idx, index_paths


def _restore_sdf_poses(
    exact_tmpl: Chem.Mol,
    out_sdf: Path,
    orig_title: str,
    *,
    apply_epik: bool,
) -> list[tuple[float, Chem.Mol]]:
    epik_pen = 0.0
    if apply_epik:
        if not exact_tmpl.HasProp("r_epik_State_Penalty"):
            raise KeyError(
                f"FATAL: 'r_epik_State_Penalty' missing on template for '{orig_title}'!"
            )
        epik_pen = float(exact_tmpl.GetProp("r_epik_State_Penalty").strip())

    protomer_pairs: list[tuple[float, Chem.Mol]] = []
    pose_mols = read_all_sdf_mols(out_sdf, sanitize=False)
    for pose_mol in pose_mols:
        raw_vina_score = extract_unidock_energy_from_mol(pose_mol)
        total_vina_score = raw_vina_score + epik_pen
        restored_mol = transfer_coordinates_to_template(
            template_mol=exact_tmpl,
            source_mol=pose_mol,
            relax_missing_hydrogens=True,
        )
        restored_mol.SetProp("_Name", orig_title)
        restored_mol.SetProp("s_m_title", orig_title)
        restored_mol.SetProp("unidock_raw_vina_score", f"{raw_vina_score:.3f}")
        restored_mol.SetProp("unidock_epik_penalty", f"{epik_pen:.3f}")
        restored_mol.SetProp("unidock_vina_score", f"{total_vina_score:.3f}")
        restored_mol.SetProp("minimizedAffinity", f"{total_vina_score:.3f}")
        protomer_pairs.append((total_vina_score, restored_mol))
    return protomer_pairs


def _collect_and_write_poses(
    templates_by_idx: dict[int, tuple[str, Chem.Mol, Path, int]],
    out_dir: Path,
    *,
    apply_epik: bool,
    num_modes: int,
    out_sdf_path: Path,
    lig_path: Path,
) -> None:
    poses_by_title: dict[str, list[tuple[float, Chem.Mol]]] = {}
    for idx in sorted(templates_by_idx.keys()):
        orig_title, exact_tmpl, in_pdbqt, _ = templates_by_idx[idx]
        out_pdbqt = out_dir / f"lig_{idx:05d}_out.pdbqt"
        out_sdf = out_dir / f"lig_{idx:05d}_out.sdf"

        if out_pdbqt.exists() and out_pdbqt.stat().st_size > 0:
            protomer_pairs = restore_unidock_pdbqt_poses(
                exact_tmpl, in_pdbqt, out_pdbqt, orig_title, apply_epik
            )
        elif out_sdf.exists() and out_sdf.stat().st_size > 0:
            protomer_pairs = _restore_sdf_poses(
                exact_tmpl, out_sdf, orig_title, apply_epik=apply_epik
            )
        else:
            if len(templates_by_idx) == 1:
                raise FileNotFoundError(
                    f"FATAL: Uni-Dock produced neither output PDBQT nor SDF for record {idx} ('{orig_title}')!"
                )
            _LOGGER.warning(
                "Uni-Dock produced zero poses for batch record %d ('%s'); skipping.",
                idx,
                orig_title,
            )
            continue

        protomer_pairs.sort(key=lambda x: x[0])
        poses_by_title.setdefault(orig_title, []).extend(protomer_pairs[:num_modes])

    # Sort poses across all LigPrep protomers of a substance strictly by physical
    # Vina energy (including Epik state penalty) and retain top `num_modes` poses.
    out_sdf_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out_sdf = f"{out_sdf_path}.tmp"
    total_written = 0
    with Chem.SDWriter(tmp_out_sdf) as writer:
        writer.SetForceV3000(False)
        for pose_list in poses_by_title.values():
            pose_list.sort(key=lambda x: x[0])
            for rank_idx, (_, r_mol) in enumerate(pose_list[:num_modes], start=1):
                r_mol.SetProp("unidock_mode_rank", str(rank_idx))
                writer.write(r_mol)
                total_written += 1

    if total_written == 0:
        raise RuntimeError(f"FATAL: Zero valid docked poses written for {lig_path}!")

    os.replace(tmp_out_sdf, out_sdf_path)



def _count_completed_outputs(out_dir: Path) -> int:
    """Counts non-empty docked ligand output files in `out_dir` without globbing."""
    completed: set[str] = set()
    if not out_dir.is_dir():
        return 0
    with os.scandir(out_dir) as entries:
        for entry in entries:
            if not entry.is_file():
                continue
            name = entry.name
            if name.endswith("_out.pdbqt"):
                stem = name.removesuffix("_out.pdbqt")
            elif name.endswith("_out.sdf"):
                stem = name.removesuffix("_out.sdf")
            else:
                continue
            if entry.stat().st_size > 0:
                completed.add(stem)
    return len(completed)


def _format_ligand_eta(done: int, total: int, elapsed_s: float) -> tuple[str, str]:
    if done <= 0 or elapsed_s <= 0.0:
        return "--", "--:--"
    rate = done / elapsed_s
    speed_str = f"{rate:.2f} lig/s"
    remaining = max(0, total - done)
    if remaining == 0:
        return speed_str, "0s"
    eta_s = int(remaining / rate)
    mins, secs = divmod(eta_s, 60)
    hours, mins = divmod(mins, 60)
    eta_str = f"{hours}h {mins:02d}m" if hours > 0 else f"{mins}m {secs:02d}s"
    return speed_str, eta_str


def _run_unidock_with_progress(
    cmd: list[str],
    *,
    out_log_path: Path,
    out_dir: Path,
    total_ligands: int,
    poll_interval_s: float = _PROGRESS_POLL_INTERVAL_S,
) -> int:
    """Executes Uni-Dock while emitting live per-ligand and GPU telemetry."""
    task_id = (
        os.environ[TELEMETRY_TASK_ID_ENV].strip()
        if TELEMETRY_TASK_ID_ENV in os.environ
        else ""
    )
    resolved_sink = default_telemetry_sink() if task_id else NullTelemetrySink()
    sink = None if isinstance(resolved_sink, NullTelemetrySink) else resolved_sink
    node_name = socket.gethostname()
    t0 = time.monotonic()

    with out_log_path.open("w", encoding="utf-8") as log_f:
        with subprocess.Popen(
            cmd,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            env=os.environ.copy(),
        ) as proc:
            while True:
                rc = proc.poll()
                elapsed = max(0.0, time.monotonic() - t0)
                if sink is not None:
                    done = min(total_ligands, _count_completed_outputs(out_dir))
                    speed_str, eta_str = _format_ligand_eta(done, total_ligands, elapsed)
                    sink.emit(
                        {
                            "task": task_id,
                            "tool": "unidock",
                            "event": "update",
                            "step": done,
                            "total": max(1, total_ligands),
                            "step_info": f"{done}/{total_ligands} ligs",
                            "speed": speed_str,
                            "eta": eta_str,
                            "node": node_name,
                            "hardware": sample_hardware(allocated_cores=1, uses_gpu=True),
                        }
                    )
                if rc is not None:
                    return rc
                if elapsed > _UNIDOCK_TIMEOUT_S:
                    proc.kill()
                    proc.wait()
                    raise TimeoutError(
                        f"Uni-Dock timed out after {_UNIDOCK_TIMEOUT_S}s"
                    )
                time.sleep(poll_interval_s)


def main() -> None:
    args = _parse_args()

    rec_path = Path(args.receptor).resolve()
    lig_path = Path(args.ligand).resolve()
    ref_path = Path(args.ref_ligand).resolve()

    if not rec_path.exists() or rec_path.stat().st_size == 0:
        raise FileNotFoundError(f"FATAL: Receptor file missing or empty: {rec_path}")

    box_geom = compute_autobox_geometry(ref_path, args.autobox_add)
    cx, cy, cz = box_geom["autobox_center"]
    sx, sy, sz = (
        parse_box_dims(args.box_dims)
        if str(args.box_dims).strip()
        else box_geom["autobox_size"]
    )

    scratch_root = resolve_node_scratch_dir()
    with tempfile.TemporaryDirectory(
        prefix="unidock_work_", dir=str(scratch_root)
    ) as work_str:
        work_dir = Path(work_str)
        in_dir = work_dir / "in_ligs"
        out_dir = work_dir / "out_ligs"
        in_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        if rec_path.suffix.lower() == ".pdbqt":
            rec_pdbqt = rec_path
        else:
            rec_pdbqt = work_dir / "receptor.pdbqt"
            convert_receptor_pdb_to_pdbqt(rec_path, rec_pdbqt)

        if args.scoring == "ad4":
            _validate_ad4_receptor_charges(rec_pdbqt)

        templates_by_idx, index_paths = _prepare_ligand_pdbqts(lig_path, in_dir)
        ligand_index_file = work_dir / "ligand_index.txt"
        ligand_index_file.write_text("\n".join(index_paths) + "\n", encoding="utf-8")

        unidock_bin = str(
            resolve_binary(str(args.unidock_bin).strip() or "unidock", containers_bin_dir=_DEFAULT_CONTAINERS_BIN_DIR)
        )
        cmd = [
            unidock_bin,
            "--receptor",
            str(rec_pdbqt),
            "--ligand_index",
            str(ligand_index_file),
            "--center_x",
            f"{cx:.4f}",
            "--center_y",
            f"{cy:.4f}",
            "--center_z",
            f"{cz:.4f}",
            "--size_x",
            f"{sx:.4f}",
            "--size_y",
            f"{sy:.4f}",
            "--size_z",
            f"{sz:.4f}",
            "--search_mode",
            str(args.search_mode),
            "--scoring",
            str(args.scoring),
            "--refine_step",
            str(args.refine_step),
            "--num_modes",
            str(args.num_modes),
            "--energy_range",
            str(args.energy_range),
            "--seed",
            str(args.seed),
            "--dir",
            str(out_dir),
        ]

        out_log_path = Path(args.out_log)
        out_log_path.parent.mkdir(parents=True, exist_ok=True)
        _LOGGER.info("Exec: %s", " ".join(cmd))
        returncode = _run_unidock_with_progress(
            cmd,
            out_log_path=out_log_path,
            out_dir=out_dir,
            total_ligands=len(templates_by_idx),
        )

        log_text = (
            out_log_path.read_text(encoding="utf-8", errors="ignore")
            if out_log_path.exists()
            else ""
        )
        if returncode != 0:
            _LOGGER.error(
                "Uni-Dock failed with exit code %d!\n%s", returncode, log_text
            )
            raise RuntimeError(
                f"FATAL: Uni-Dock failed with exit code {returncode}!\n{log_text}"
            )

        has_flexible_ligand = any(
            n_tor > 0 for _, _, _, n_tor in templates_by_idx.values()
        )
        if has_flexible_ligand and "No fragment info, using rigid docking" in log_text:
            raise RuntimeError(
                "FATAL METHODOLOGY VIOLATION: Uni-Dock reverted to rigid docking despite flexible ligand input!"
            )

        _collect_and_write_poses(
            templates_by_idx,
            out_dir,
            apply_epik=args.epik_penalties.lower() == "true",
            num_modes=int(args.num_modes),
            out_sdf_path=Path(args.out_sdf),
            lig_path=lig_path,
        )


if __name__ == "__main__":
    main()
