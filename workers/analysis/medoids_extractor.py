#!/usr/bin/env python3
"""
=========================================================================================
MODULE: workers.analysis.medoids_extractor
=========================================================================================
ARCHITECTURAL ROLE:
  Distributed Slurm worker that extracts physical 3D medoid complexes (Protein, Ligand,
  Cofactors, and Ions) from cleaned MD trajectories in `$SLURM_TMPDIR` without PDB
  element corruption, converts structures to Maestro `.mae` via `structconvert`, and
  emits a structured TSV receipt for 3NF SQLite synchronization.
=========================================================================================
"""

import argparse
import json
from pathlib import Path
import tempfile
import MDAnalysis as mda
from rdkit import Chem
from core.chem.constants import deduce_atom_element
from core.chem.formats.sdf import read_first_sdf_mol, write_v2000_sdf
from core.chem.isomorphism import transfer_coordinates_to_template
from core.runtime.executor import resolve_container_binary, run_isolated_cmd


def convert_to_mae(src_path: Path, dst_path: Path) -> None:
    """
    =====================================================================================
    ARCHITECTURAL BOUNDARY: CROSS-RUNTIME ISOLATION CONTRACT
    =====================================================================================
    Converts PDB/SDF deliverables into Maestro `.mae` format by invoking the isolated
    `/opt/containers/bin/schrodinger` wrapper (`run structconvert`) with strict timeout
    and output verification.
    =====================================================================================
    """
    schrod_bin = resolve_container_binary(
        "schrodinger", "/opt/containers/bin/schrodinger"
    )
    run_isolated_cmd(
        [schrod_bin, "run", "structconvert", str(src_path), str(dst_path)],
        desc=f"schrodinger run structconvert {src_path.name} -> {dst_path.name}",
        timeout_s=600,
        env=None,
        input_text=None,
    )
    if not dst_path.exists() or dst_path.stat().st_size == 0:
        raise RuntimeError(
            f"FATAL: structconvert failed to produce non-empty MAE file: {dst_path}"
        )


def _find_exact_frame_by_time(
    u: mda.Universe, target_time_ns: float, rep_name: str, basin_rank: int
) -> int:
    """Finds the exact raw trajectory frame matching `target_time_ns` within half a frame step."""
    n_frames = len(u.trajectory)
    if n_frames == 0:
        raise ValueError(
            f"FATAL: Trajectory for replicate '{rep_name}' contains 0 frames!"
        )
    if n_frames >= 2:
        dt_ns = abs(float(u.trajectory[1].time - u.trajectory[0].time)) / 1000.0
        if dt_ns <= 0.0:
            raise ValueError(
                f"FATAL: Non-positive trajectory frame interval ({dt_ns} ns) in replicate '{rep_name}'!"
            )
        tol_ns = 0.51 * dt_ns
    else:
        tol_ns = 0.001

    best_idx = -1
    best_err = float("inf")
    for ts in u.trajectory:
        err = abs((float(ts.time) / 1000.0) - target_time_ns)
        if err < best_err:
            best_err = err
            best_idx = int(ts.frame)

    if best_idx < 0 or best_err > tol_ns:
        raise ValueError(
            f"FATAL: Medoid timestamp {target_time_ns:.4f} ns for basin #{basin_rank} not found "
            f"in replicate '{rep_name}' (closest error: {best_err:.4f} ns > tolerance {tol_ns:.4f} ns)!"
        )
    return best_idx


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract medoid complexes on Slurm node"
    )
    parser.add_argument("--spec", required=True, help="Task specification JSON")
    parser.add_argument(
        "--ref_pdb", required=True, help="Node-local staged reference PDB"
    )
    parser.add_argument(
        "--xtcs", nargs="+", required=True, help="Node-local staged replicate XTCs"
    )
    parser.add_argument(
        "--rep_names",
        nargs="+",
        required=True,
        help="Replicate labels matching --xtcs order",
    )
    parser.add_argument(
        "--template_sdfs",
        nargs="*",
        default=[],
        help="Node-local staged SubstanceState template SDFs",
    )
    parser.add_argument("--outdir", default=".", help="Local output scratch directory")
    args = parser.parse_args()

    spec_file = Path(args.spec).resolve()
    if not spec_file.exists():
        raise FileNotFoundError(f"FATAL: Specification JSON not found: {spec_file}")

    with open(spec_file, "r", encoding="utf-8") as f:
        spec = json.load(f)

    target_name = str(spec["target_name"])
    system_name = str(spec["system_name"])
    clustering_name = str(spec["clustering_name"])
    parent_frame_id = spec["parent_frame_id"]
    feature_group = str(spec["feature_group"])
    align_group = str(spec["align_group"])
    dim_reduction = str(spec["dim_reduction"])

    ref_pdb_path = Path(args.ref_pdb).resolve()
    if not ref_pdb_path.exists() or ref_pdb_path.stat().st_size == 0:
        raise FileNotFoundError(f"FATAL: Staged reference PDB missing: {ref_pdb_path}")

    clean_xtcs: list[Path] = []
    for raw_arg in args.xtcs:
        for tok in str(raw_arg).split():
            t_c = tok.strip()
            if t_c:
                p_x = Path(t_c).resolve()
                if not p_x.exists() or p_x.stat().st_size == 0:
                    raise FileNotFoundError(
                        f"FATAL: Staged replicate XTC missing or empty: {p_x}"
                    )
                clean_xtcs.append(p_x)

    clean_reps: list[str] = []
    for raw_rep in args.rep_names:
        for r_tok in str(raw_rep).split():
            r_c = r_tok.strip()
            if r_c:
                clean_reps.append(r_c)

    if len(clean_xtcs) != len(clean_reps):
        raise ValueError(
            f"FATAL: Staged XTC count ({len(clean_xtcs)}) does not match replicate_names count ({len(clean_reps)})!"
        )

    xtc_by_rep: dict[str, Path] = {}
    for rep_lbl, xtc_p in zip(clean_reps, clean_xtcs):
        if rep_lbl in xtc_by_rep:
            raise ValueError(
                f"FATAL: Duplicate replicate identifier '{rep_lbl}' in medoid extraction!"
            )
        xtc_by_rep[rep_lbl] = xtc_p

    staged_tmpls: list[Path] = []
    for raw_t in args.template_sdfs:
        for t_tok in str(raw_t).split():
            t_c = t_tok.strip()
            if t_c:
                p_t = Path(t_c).resolve()
                if not p_t.exists() or p_t.stat().st_size == 0:
                    raise FileNotFoundError(
                        f"FATAL: Staged template SDF missing or empty: {p_t}"
                    )
                staged_tmpls.append(p_t)

    lig_spec = spec["ligand"] if "ligand" in spec else None
    cofactors_spec = spec["cofactors"] if "cofactors" in spec else []
    clusters = spec["clusters"] if "clusters" in spec else []

    out_base = Path(args.outdir).resolve()
    receipt_lines: list[str] = []
    universe_cache: dict[str, mda.Universe] = {}

    for cl in clusters:
        rank = int(cl["rank"])
        m_rep = str(cl["medoid_replicate"])
        m_time_ns = float(cl["medoid_time_ns"])
        pop = float(cl["population"])
        spread = float(cl["spread"])

        if m_rep not in xtc_by_rep:
            raise KeyError(
                f"FATAL: Medoid replicate '{m_rep}' for basin #{rank} not found in staged replicates {sorted(xtc_by_rep.keys())}!"
            )

        if m_rep not in universe_cache:
            u_rep = mda.Universe(str(ref_pdb_path), str(xtc_by_rep[m_rep]))
            u_rep.guess_TopologyAttrs(to_guess=["elements", "masses"])
            universe_cache[m_rep] = u_rep

        u = universe_cache[m_rep]
        protein_atoms = u.select_atoms("protein")
        if len(protein_atoms) == 0:
            raise ValueError(f"FATAL: Zero protein atoms found in {ref_pdb_path.name}!")

        m_frame = _find_exact_frame_by_time(u, m_time_ns, m_rep, rank)
        u.trajectory[m_frame]

        new_frame_name = f"{system_name}_{clustering_name}_c{rank}"
        frame_dir = out_base / "targets" / target_name / "frames" / new_frame_name
        frame_dir.mkdir(parents=True, exist_ok=True)

        rec_pdb = frame_dir / "receptor.pdb"
        rec_mae = frame_dir / "receptor.mae"
        protein_atoms.write(str(rec_pdb))
        convert_to_mae(rec_pdb, rec_mae)

        rel_rec_pdb = f"targets/{target_name}/frames/{new_frame_name}/receptor.pdb"
        rel_rec_mae = (
            f"targets/{target_name}/frames/{new_frame_name}/receptor.mae"
            if rec_mae.exists() and rec_mae.stat().st_size > 0
            else "None"
        )

        receipt_lines.append(
            f"FRAME\t{target_name}\t{new_frame_name}\t{rel_rec_pdb}\t{rel_rec_mae}\t"
            f"{parent_frame_id}\t{rank}\t{pop}\t{spread}\t{feature_group}\t{align_group}\t{dim_reduction}"
        )

        def _extract_small_molecule(
            mol_spec: dict[str, str | int | bool], is_primary_ligand: bool
        ) -> tuple[str, str]:
            res_clean = str(mol_spec["res_name"]).strip().upper()
            inchikey = str(mol_spec["inchikey"])
            state_id = int(mol_spec["state_id"])
            is_ion = bool(mol_spec["is_ion"]) if "is_ion" in mol_spec else False
            copy_idx = int(mol_spec["copy_idx"])
            copy_count = int(mol_spec["copy_count"])

            matching_atoms = u.select_atoms(f"resname {res_clean}")
            if len(matching_atoms) == 0:
                raise ValueError(
                    f"FATAL: Molecule '{res_clean}' not found in frame {m_frame} of {system_name}!"
                )
            res_group = matching_atoms.residues
            if len(res_group) != copy_count:
                raise ValueError(
                    f"FATAL: Expected {copy_count} residue(s) with resname '{res_clean}' "
                    f"in frame {m_frame} of {system_name}, found {len(res_group)}!"
                )
            if copy_idx < 0 or copy_idx >= len(res_group):
                raise IndexError(
                    f"FATAL: copy_idx={copy_idx} out of range for resname '{res_clean}' "
                    f"({len(res_group)} residue(s) in {system_name})!"
                )
            mol_atoms = res_group[copy_idx].atoms

            if "template_idx" in mol_spec and staged_tmpls:
                t_idx = int(mol_spec["template_idx"])
                if t_idx < 0 or t_idx >= len(staged_tmpls):
                    raise IndexError(
                        f"FATAL: template_idx={t_idx} out of range for staged templates ({len(staged_tmpls)})!"
                    )
                tmpl_path = staged_tmpls[t_idx]
            else:
                tmpl_path = Path(str(mol_spec["template_sdf"])).resolve()
            tmpl_mol = read_first_sdf_mol(tmpl_path, sanitize=False)

            if is_ion:
                if len(mol_atoms) != 1:
                    raise ValueError(
                        f"FATAL: Ion '{res_clean}' (copy {copy_idx}) in {system_name} "
                        f"has {len(mol_atoms)} atoms, expected 1!"
                    )
                raw_positions = mol_atoms.positions
                restored_pose = Chem.Mol(tmpl_mol)
                restored_pose.GetConformer().SetAtomPosition(
                    0,
                    [
                        float(raw_positions[0][0]),
                        float(raw_positions[0][1]),
                        float(raw_positions[0][2]),
                    ],
                )
            else:
                mol_atoms.elements = [
                    deduce_atom_element(str(a.name), "", True) for a in mol_atoms
                ]
                with tempfile.TemporaryDirectory() as tmp_dir:
                    tmp_pdb = Path(tmp_dir) / f"{res_clean}.pdb"
                    mol_atoms.write(str(tmp_pdb))
                    src_mol = Chem.MolFromPDBFile(
                        str(tmp_pdb), removeHs=False, sanitize=False
                    )
                if src_mol is None:
                    raise ValueError(
                        f"FATAL: RDKit failed to parse extracted PDB for '{res_clean}' "
                        f"(copy {copy_idx}) in frame {m_frame} of {system_name}!"
                    )
                restored_pose = transfer_coordinates_to_template(
                    template_mol=tmpl_mol,
                    source_mol=src_mol,
                    relax_missing_hydrogens=False,
                )

            copy_suffix = f"_{copy_idx + 1}" if copy_count > 1 else ""
            pose_name = f"{new_frame_name}_{res_clean}{copy_suffix}_centroid"
            pose_dir = out_base / "substances" / inchikey / "poses" / pose_name
            pose_dir.mkdir(parents=True, exist_ok=True)
            pose_sdf = pose_dir / f"{res_clean}_pose.sdf"
            pose_mae = pose_dir / f"{res_clean}_pose.mae"

            write_v2000_sdf(pose_sdf, [restored_pose])
            convert_to_mae(pose_sdf, pose_mae)

            rel_sdf = f"substances/{inchikey}/poses/{pose_name}/{res_clean}_pose.sdf"
            rel_mae = (
                f"substances/{inchikey}/poses/{pose_name}/{res_clean}_pose.mae"
                if pose_mae.exists() and pose_mae.stat().st_size > 0
                else "None"
            )

            lig_flag = "1" if is_primary_ligand else "0"
            receipt_lines.append(
                f"POSE\t{new_frame_name}\t{pose_name}\t{inchikey}\t{res_clean}\t{state_id}\t{rel_sdf}\t{rel_mae}\t{lig_flag}"
            )
            return pose_name, res_clean

        lig_pose_name = ""
        lig_res_name = ""
        if lig_spec:
            lig_pose_name, lig_res_name = _extract_small_molecule(
                lig_spec, is_primary_ligand=True
            )

        cof_pose_names: list[str] = []
        for cof in cofactors_spec:
            c_pname, _ = _extract_small_molecule(cof, is_primary_ligand=False)
            cof_pose_names.append(c_pname)

        sys_name = (
            f"{new_frame_name}_{lig_res_name}" if lig_res_name else new_frame_name
        )
        cof_str = ",".join(cof_pose_names)
        receipt_lines.append(
            f"SYSTEM\t{target_name}\t{sys_name}\t{new_frame_name}\t{lig_pose_name}\t{cof_str}"
        )

    out_receipt = out_base / "extract_medoids_receipt.tsv"
    out_receipt.write_text("\n".join(receipt_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
