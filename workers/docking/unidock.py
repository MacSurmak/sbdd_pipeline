#!/usr/bin/env python3
"""
=========================================================================================
MODULE: workers.docking.unidock
=========================================================================================
ARCHITECTURAL ROLE:
  High-throughput GPU docking worker for Uni-Dock.
  Executes entirely inside node-local scratch (`$SLURM_TMPDIR`), computes pocket box
  bounds via `core.chem.box.compute_autobox_geometry`, prepares flexible ligand torsion
  trees via `core.chem.formats.pdbqt`, runs GPU batch sampling, and restores exact
  chemical topology and explicit hydrogens via `core.chem.isomorphism`.
=========================================================================================
"""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from rdkit import Chem, RDLogger
from core.chem.box import compute_autobox_geometry
from core.chem.formats.pdbqt import (
    convert_prepared_mol_to_pdbqt,
    convert_receptor_pdb_to_pdbqt,
)
from core.chem.formats.sdf import extract_mol_title, read_all_sdf_mols
from core.chem.isomorphism import (
    extract_unidock_energy_from_mol,
    restore_unidock_pdbqt_poses,
    transfer_coordinates_to_template,
)
from core.runtime.executor import resolve_container_binary, resolve_node_scratch_dir

RDLogger.DisableLog("rdApp.*")


def main() -> None:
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
    parser.add_argument("--gnina_enabled", required=True, choices=["true", "false"])
    parser.add_argument("--out_sdf", required=True)
    parser.add_argument("--out_log", required=True)
    args = parser.parse_args()

    rec_path = Path(args.receptor).resolve()
    lig_path = Path(args.ligand).resolve()
    ref_path = Path(args.ref_ligand).resolve()

    if not rec_path.exists() or rec_path.stat().st_size == 0:
        raise FileNotFoundError(f"FATAL: Receptor file missing or empty: {rec_path}")

    box_geom = compute_autobox_geometry(ref_path, args.autobox_add)
    cx, cy, cz = box_geom["autobox_center"]
    sx, sy, sz = box_geom["autobox_size"]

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
            rec_charges = [
                abs(float(ln[70:76].strip()))
                for ln in rec_pdbqt.read_text(encoding="utf-8", errors="ignore").splitlines()
                if ln.startswith(("ATOM  ", "HETATM")) and len(ln) >= 76 and ln[70:76].strip()
            ]
            if not rec_charges or max(rec_charges) < 1e-6:
                raise ValueError(
                    f"FATAL: Uni-Dock scoring='ad4' requires non-zero atomic partial charges on receptor PDBQT ({rec_pdbqt.name}), "
                    "but all receptor charges are 0.000! Use scoring='vina' or 'vinardo', or provide a charged AD4 receptor."
                )

        templates_by_idx: dict[int, tuple[str, Chem.Mol, Path, int]] = {}
        index_paths: list[str] = []

        input_mols = read_all_sdf_mols(lig_path, sanitize=True)
        for idx, tmpl_mol in enumerate(input_mols):
            t_name = extract_mol_title(tmpl_mol)
            if not t_name:
                raise ValueError(
                    f"FATAL: Unnamed molecule at index {idx} in {lig_path}!"
                )

            single_pdbqt = in_dir / f"lig_{idx:05d}.pdbqt"
            n_torsions = convert_prepared_mol_to_pdbqt(tmpl_mol, single_pdbqt)
            templates_by_idx[idx] = (
                t_name,
                Chem.Mol(tmpl_mol),
                single_pdbqt,
                n_torsions,
            )
            index_paths.append(str(single_pdbqt))

        ligand_index_file = work_dir / "ligand_index.txt"
        ligand_index_file.write_text("\n".join(index_paths) + "\n", encoding="utf-8")

        unidock_bin = resolve_container_binary("unidock", "/opt/containers/bin/unidock")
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

        print(f"Exec: {' '.join(cmd)}", flush=True)
        with open(args.out_log, "w", encoding="utf-8") as log_f:
            res = subprocess.run(
                cmd,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                check=False,
                env=os.environ.copy(),
                timeout=14400,
            )

        log_text = (
            Path(args.out_log).read_text(errors="ignore")
            if Path(args.out_log).exists()
            else ""
        )
        if res.returncode != 0:
            print(
                f"FATAL: Uni-Dock failed with exit code {res.returncode}!\n"
                f"{log_text}",
                file=sys.stderr,
                flush=True,
            )
            sys.exit(res.returncode)

        has_flexible_ligand = any(
            n_tor > 0 for _, _, _, n_tor in templates_by_idx.values()
        )
        if has_flexible_ligand and "No fragment info, using rigid docking" in log_text:
            raise RuntimeError(
                "FATAL METHODOLOGY VIOLATION: Uni-Dock reverted to rigid docking despite flexible ligand input!"
            )

        apply_epik = args.epik_penalties.lower() == "true"
        poses_by_title: dict[str, list[tuple[float, Chem.Mol]]] = {}
        for idx in sorted(templates_by_idx.keys()):
            orig_title, exact_tmpl, in_pdbqt, _ = templates_by_idx[idx]
            out_pdbqt = out_dir / f"lig_{idx:05d}_out.pdbqt"
            out_sdf = out_dir / f"lig_{idx:05d}_out.sdf"

            protomer_pairs: list[tuple[float, Chem.Mol]] = []
            if out_pdbqt.exists() and out_pdbqt.stat().st_size > 0:
                protomer_pairs = restore_unidock_pdbqt_poses(
                    exact_tmpl, in_pdbqt, out_pdbqt, orig_title, apply_epik
                )
            elif out_sdf.exists() and out_sdf.stat().st_size > 0:
                epik_pen = 0.0
                if apply_epik:
                    if not exact_tmpl.HasProp("r_epik_State_Penalty"):
                        raise KeyError(
                            f"FATAL: 'r_epik_State_Penalty' missing on template for '{orig_title}'!"
                        )
                    epik_pen = float(exact_tmpl.GetProp("r_epik_State_Penalty").strip())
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
                    restored_mol.SetProp(
                        "unidock_raw_vina_score", f"{raw_vina_score:.3f}"
                    )
                    restored_mol.SetProp("unidock_epik_penalty", f"{epik_pen:.3f}")
                    restored_mol.SetProp(
                        "unidock_vina_score", f"{total_vina_score:.3f}"
                    )
                    restored_mol.SetProp("minimizedAffinity", f"{total_vina_score:.3f}")
                    protomer_pairs.append((total_vina_score, restored_mol))
            else:
                raise FileNotFoundError(
                    f"FATAL: Uni-Dock produced neither output PDBQT nor SDF for record {idx} ('{orig_title}')!"
                )

            protomer_pairs.sort(key=lambda x: x[0])
            if orig_title not in poses_by_title:
                poses_by_title[orig_title] = []
            poses_by_title[orig_title].extend(protomer_pairs[: args.num_modes])

        # Always sort poses across all LigPrep protomers of a substance strictly by physical
        # Vina energy (including Epik state penalty) and retain the top `num_modes` poses.
        tmp_out_sdf = f"{args.out_sdf}.tmp"
        total_written = 0
        with Chem.SDWriter(tmp_out_sdf) as writer:
            writer.SetForceV3000(False)
            for pose_list in poses_by_title.values():
                pose_list.sort(key=lambda x: x[0])
                for rank_idx, (_, r_mol) in enumerate(
                    pose_list[: args.num_modes], start=1
                ):
                    r_mol.SetProp("unidock_mode_rank", str(rank_idx))
                    writer.write(r_mol)
                    total_written += 1

        if total_written == 0:
            raise RuntimeError(
                f"FATAL: Zero valid docked poses written for {lig_path}!"
            )

        os.replace(tmp_out_sdf, args.out_sdf)


if __name__ == "__main__":
    main()
