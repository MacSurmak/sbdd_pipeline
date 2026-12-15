#!/usr/bin/env python3
"""
=========================================================================================
MODULE: sbdd.engines.prep.scripts.prime_mmgbsa
=========================================================================================
ARCHITECTURAL ROLE & DRY CONSOLIDATION:
  Unified Prime MM-GBSA free-energy rescoring and Pose Viewer filtering worker executed
  inside the Schrödinger Apptainer container (`/opt/containers/bin/schrodinger`).
=========================================================================================
"""

import argparse
import json
from pathlib import Path
import sys
from typing import Final
from schrodinger import structure

SCRIPT_DIR: Final[Path] = Path(__file__).resolve().parent
PROJECT_ROOT: Final[Path] = SCRIPT_DIR.parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sbdd.engines.prep.scripts.common import (
    distill_schrodinger_errors,
    get_tool,
    resolve_schrodinger_jobdb_env,
    run_schrodinger_cmd,
)


def _extract_structure_title(st: structure.Structure) -> str:
    """Extracts the canonical ligand title from a Maestro or SDF structure record."""
    if "s_m_title" in st.property and st.property["s_m_title"] is not None:
        t_val = str(st.property["s_m_title"]).strip()
        if t_val:
            return t_val
    return str(st.title).strip() if st.title else ""


def _load_assembled_receptor(
    frame_name: str,
    rec_mae_path: Path,
    *,
    is_membrane: bool,
    cofactor_maes: list[str],
) -> structure.Structure:
    if not rec_mae_path.exists() or rec_mae_path.stat().st_size == 0:
        raise FileNotFoundError(
            f"FATAL: Prepared receptor MAE missing or empty for frame '{frame_name}': {rec_mae_path}"
        )
    receptor = structure.StructureReader.read(str(rec_mae_path))
    if is_membrane:
        for req_prop in (
            "r_psp_Prime_Membrane_Thickness",
            "r_psp_Memb1_z",
            "r_psp_Memb2_z",
        ):
            if req_prop not in receptor.property or receptor.property[req_prop] is None:
                raise ValueError(
                    f"FATAL MEMBRANE INTEGRITY VIOLATION: Membrane is enabled, "
                    f"but receptor '{rec_mae_path.name}' (frame '{frame_name}') is missing '{req_prop}'!"
                )
        mem_thick = float(receptor.property["r_psp_Prime_Membrane_Thickness"])
        if mem_thick <= 0.0:
            raise ValueError(
                f"FATAL: Non-positive membrane thickness ({mem_thick} A) in {rec_mae_path}!"
            )

    for cof_mae_str in cofactor_maes:
        cof_p = Path(str(cof_mae_str)).resolve()
        if not cof_p.exists() or cof_p.stat().st_size == 0:
            raise FileNotFoundError(
                f"FATAL: Structural cofactor/ion MAE missing for frame '{frame_name}': {cof_p}"
            )
        receptor.extend(structure.StructureReader.read(str(cof_p)))
    receptor.property["b_glide_receptor"] = 1
    return receptor


def _extract_ordered_tagged_poses(
    poses_spec_list: list[dict[str, str | int]],
) -> list[structure.Structure]:
    needed_by_sdf: dict[str, dict[tuple[str, int], int]] = {}
    for item in poses_spec_list:
        dp_id = int(item["docked_pose_id"])
        sub_name = str(item["substance_name"]).strip()
        mode_idx = int(item["mode_index"])
        sdf_str = str(Path(str(item["source_sdf"])).resolve())
        needed_by_sdf.setdefault(sdf_str, {})[(sub_name, mode_idx)] = dp_id

    extracted_by_dpid: dict[int, structure.Structure] = {}
    for sdf_str, target_map in needed_by_sdf.items():
        sdf_p = Path(sdf_str)
        if not sdf_p.exists() or sdf_p.stat().st_size == 0:
            raise FileNotFoundError(f"FATAL: Source docked SDF missing or empty: {sdf_p}")
        mode_counters: dict[str, int] = {}
        with structure.StructureReader(str(sdf_p)) as reader:
            for st in reader:
                t_name = _extract_structure_title(st)
                if not t_name:
                    continue
                cur_m = mode_counters.get(t_name, 0) + 1
                mode_counters[t_name] = cur_m
                dp_id = target_map.get((t_name, cur_m))
                if dp_id is not None:
                    pose_copy = st.copy()
                    tagged_title = f"{t_name}__dpid_{dp_id}"
                    pose_copy.title = tagged_title
                    pose_copy.property["s_m_title"] = tagged_title
                    extracted_by_dpid[dp_id] = pose_copy

    ordered_poses: list[structure.Structure] = []
    for item in poses_spec_list:
        dp_id = int(item["docked_pose_id"])
        if dp_id not in extracted_by_dpid:
            raise ValueError(
                f"FATAL: Could not locate mode_index={item['mode_index']} for substance "
                f"'{item['substance_name']}' (DockedPose ID {dp_id}) in {item['source_sdf']}!"
            )
        ordered_poses.append(extracted_by_dpid[dp_id])
    return ordered_poses


def cmd_filter_pv(args: argparse.Namespace) -> None:
    """Packages prepared receptor + cofactors + tagged docked poses into Pose Viewer chunks."""
    spec_path = Path(args.spec_json).resolve()
    if not spec_path.exists() or spec_path.stat().st_size == 0:
        raise FileNotFoundError(
            f"FATAL: Frame rescore specification JSON missing or empty: {spec_path}"
        )

    spec_data = json.loads(spec_path.read_text(encoding="utf-8"))
    frame_name = str(spec_data["frame_name"])
    receptor = _load_assembled_receptor(
        frame_name=frame_name,
        rec_mae_path=Path(str(spec_data["receptor_mae"])).resolve(),
        is_membrane=bool(spec_data.get("membrane", False)),
        cofactor_maes=[str(c) for c in spec_data["cofactor_maes"]],
    )

    poses_spec_list = spec_data["poses"]
    if not isinstance(poses_spec_list, list) or not poses_spec_list:
        raise ValueError(
            f"FATAL: Zero poses specified in {spec_path} for frame '{frame_name}'!"
        )
    ordered_poses = _extract_ordered_tagged_poses(poses_spec_list)

    if args.output:
        with structure.StructureWriter(args.output) as writer:
            writer.append(receptor)
            for pose in ordered_poses:
                writer.append(pose)

    b_size = int(spec_data["batch_size"])
    if b_size <= 0:
        raise ValueError(f"FATAL: Invalid non-positive batch_size: {b_size}")

    for chunk_idx, i in enumerate(range(0, len(ordered_poses), b_size)):
        chunk = ordered_poses[i : i + b_size]
        chunk_file = f"{args.out_prefix}_c{chunk_idx:04d}.maegz"
        with structure.StructureWriter(chunk_file) as writer:
            writer.append(receptor)
            for pose in chunk:
                writer.append(pose)


def cmd_prime_mmgbsa(args: argparse.Namespace) -> None:
    """Runs Schrödinger Prime MM-GBSA and normalizes output CSV/MAEGZ names."""
    env = resolve_schrodinger_jobdb_env()
    job_name = f"{args.job_id}_mmgbsa"

    cmd = get_tool("prime_mmgbsa") + [
        "-job_type",
        str(args.job_type),
        "-csv_output",
        "yes",
        "-out_type",
        "PV",
        "-jobname",
        job_name,
        "-OVERWRITE",
        "-NOJOBID",
    ]
    if args.membrane:
        cmd.append("-membrane")
    cmd.append(str(args.pv_maegz))

    run_schrodinger_cmd(cmd, env=env, job_name=job_name)

    canonical_csv = Path(f"{args.job_id}_mmgbsa-out.csv")
    canonical_mae = Path(f"{args.job_id}_mmgbsa-out.maegz")

    gen_csv_1 = Path(f"{job_name}-out.csv")
    gen_csv_2 = Path(f"{job_name}.csv")
    if not canonical_csv.exists():
        if gen_csv_1.exists():
            gen_csv_1.rename(canonical_csv)
        elif gen_csv_2.exists():
            gen_csv_2.rename(canonical_csv)

    gen_mae_1 = Path(f"{job_name}-out.maegz")
    gen_mae_2 = Path(f"{job_name}.maegz")
    if not canonical_mae.exists():
        if gen_mae_1.exists():
            gen_mae_1.rename(canonical_mae)
        elif gen_mae_2.exists():
            gen_mae_2.rename(canonical_mae)

    if not canonical_csv.exists() or not canonical_mae.exists():
        distilled = distill_schrodinger_errors(job_name, "")
        raise RuntimeError(
            f"FATAL: Prime MM-GBSA failed to generate deliverables for '{args.job_id}'! "
            f"Root Cause: {distilled}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Schrödinger Prime MM-GBSA Worker")
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    p_flt = subparsers.add_parser("filter_pv")
    p_flt.add_argument("--spec_json", required=True)
    p_flt.add_argument("--out_prefix", required=True)
    p_flt.add_argument("--output", default="")

    p_prm = subparsers.add_parser("prime_mmgbsa")
    p_prm.add_argument("--pv_maegz", required=True)
    p_prm.add_argument("--job_type", required=True)
    p_prm.add_argument("--job_id", required=True)
    p_prm.add_argument("--membrane", action="store_true")

    args = parser.parse_args()
    if args.subcommand == "filter_pv":
        cmd_filter_pv(args)
    elif args.subcommand == "prime_mmgbsa":
        cmd_prime_mmgbsa(args)


if __name__ == "__main__":
    main()
