#!/usr/bin/env python3
"""
=========================================================================================
MODULE: workers.schrodinger.prepwizard
=========================================================================================
ARCHITECTURAL ROLE & DRY CONSOLIDATION:
  Unified receptor-preparation worker executed inside the Schrödinger Apptainer runtime.
  Consolidates the 5 stages of the `PREPARE_RECEPTOR` subworkflow:
    1. `extract_complex`: Extracts pure apo protein PDB (for PPM 3.0 `immers`) and full
       holo complex MAE from a raw crystal/cryo-EM structure.
    2. `orient_complex`: Superimposes the full holo complex MAE onto the PPM 3.0 oriented
       protein PDB using C-alpha coordinates.
    3. `prepwizard`: Runs Schrödinger Protein Preparation Wizard (PROPKA + Epik + H-bond
       network optimization + restrained heavy-atom minimization) on the intact holo ensemble.
    4. `apply_membrane`: Injects implicit membrane slab properties (`r_psp_Prime_Membrane_*`)
       into the prepared MAE header.
    5. `split_prepared`: Deterministically splits the protonated complex into pure apo
       receptor (`.mae` and `.pdb`) and individual ligand/cofactor/ion poses (`.sdf` and `.mae`).
=========================================================================================
"""

import argparse
import json
from pathlib import Path
import sys
from typing import Final
from schrodinger import structure
from schrodinger.structutils import analyze, assignbondorders, rmsd, transform

SCRIPT_DIR: Final[Path] = Path(__file__).resolve().parent
PROJECT_ROOT: Final[Path] = SCRIPT_DIR.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from workers.schrodinger.common import (
    get_tool,
    reorder_structure_for_update_groups,
    resolve_schrodinger_jobdb_env,
    run_schrodinger_cmd,
)


def cmd_extract_complex(args: argparse.Namespace) -> None:
    st = structure.StructureReader.read(str(args.input), index=int(args.frame_index))
    if args.out_pure_protein:
        prot_atoms = analyze.evaluate_asl(st, "protein")
        if not prot_atoms:
            raise ValueError(
                f"FATAL: No protein atoms found for model {args.frame_index} in {args.input}!"
            )
        prot_st = st.extract(prot_atoms)
        prot_st.write(args.out_pure_protein)
    st.write(args.out_complex_mae)


def cmd_orient_complex(args: argparse.Namespace) -> None:
    raw_prot = structure.StructureReader.read(args.raw_protein, index=1)
    orient_prot = structure.StructureReader.read(args.oriented_protein, index=1)
    complex_st = structure.StructureReader.read(args.complex_mae, index=1)

    calpha_asl = "atom.ptype ' CA '"
    at_list_orig = analyze.evaluate_asl(raw_prot, calpha_asl)
    at_list_orient = analyze.evaluate_asl(orient_prot, calpha_asl)

    if len(at_list_orig) != len(at_list_orient) or len(at_list_orig) < 3:
        raise ValueError(
            "FATAL: CA atom mismatch between original and PPM-oriented protein!"
        )

    matrix = rmsd.get_super_transformation_matrix(
        orient_prot, at_list_orient, raw_prot, at_list_orig
    )
    transform.transform_structure(complex_st, matrix)
    complex_st.write(args.out_complex_mae)


def _locate_heterogen_residue(
    st: structure.Structure,
    res_clean: str,
    pose_name: str,
    req_chain: str | None,
    req_resnum: int | None,
    source_name: str,
) -> structure._Residue:
    """Deterministically locates a heterogen residue by resname and optional chain/resnum."""
    candidate_residues = [
        r for r in st.residue if r.pdbres.strip().upper() == res_clean
    ]
    if not candidate_residues:
        avail = sorted(list(set(r.pdbres.strip().upper() for r in st.residue)))
        raise ValueError(
            f"FATAL: Residue '{res_clean}' for pose '{pose_name}' not found in {source_name}! Available: {avail}"
        )

    if req_resnum is not None:
        for r in candidate_residues:
            if r.resnum == int(req_resnum) and (
                not req_chain or r.chain.strip() == str(req_chain).strip()
            ):
                return r
        raise ValueError(
            f"FATAL: Residue '{res_clean}' at {req_chain}:{req_resnum} for pose '{pose_name}' not found in {source_name}!"
        )

    if len(candidate_residues) != 1:
        raise ValueError(
            f"FATAL: Ambiguous residue '{res_clean}' ({len(candidate_residues)} copies) without resnum for pose '{pose_name}'!"
        )
    return candidate_residues[0]


def cmd_extract_heterogens(args: argparse.Namespace) -> None:
    """Extracts native 3D organic heterogens from complex_mae with CCD bond order perception."""
    complex_path = Path(args.complex_mae).resolve()
    spec_path = Path(args.poses_spec_json).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not spec_path.exists():
        raise FileNotFoundError(
            f"FATAL: Pose specification manifest not found: {spec_path}"
        )

    poses_spec = json.loads(spec_path.read_text(encoding="utf-8"))
    with structure.StructureReader(str(complex_path)) as reader:
        sts = list(reader)
    if not sts:
        raise ValueError(f"FATAL: No structures found in {complex_path}")
    st = sts[0]
    for next_st in sts[1:]:
        st.extend(next_st)

    for idx, item in enumerate(poses_spec):
        for req_k in ("res_name", "pose_name", "chain_id", "resnum", "is_ion"):
            if req_k not in item:
                raise KeyError(
                    f"FATAL: Required key '{req_k}' missing in {spec_path} entry {idx}!"
                )
        if bool(item["is_ion"]):
            continue

        res_clean = str(item["res_name"]).strip().upper()
        pose_name = str(item["pose_name"])
        matched_res = _locate_heterogen_residue(
            st=st,
            res_clean=res_clean,
            pose_name=pose_name,
            req_chain=item["chain_id"],
            req_resnum=item["resnum"],
            source_name=complex_path.name,
        )
        atoms = [a.index for a in matched_res.atom]
        het_st = st.extract(atoms)
        if len(het_st.molecule) > 1:
            raise ValueError(
                f"FATAL: Residue '{res_clean}' resolves to {len(het_st.molecule)} disconnected molecules!"
            )
        assignbondorders.assign_st(het_st, use_ccd=True)
        het_st.title = res_clean
        het_st.write(str(out_dir / f"raw_het_{idx}.sdf"))


def cmd_prepwizard(args: argparse.Namespace) -> None:
    env = resolve_schrodinger_jobdb_env()
    complex_path = Path(args.complex_mae).resolve()
    spec_path = Path(args.poses_spec_json).resolve()
    mapped_dir = Path(args.mapped_dir).resolve()
    out_path = Path(args.out_mae).resolve()

    if not spec_path.exists():
        raise FileNotFoundError(
            f"FATAL: Pose specification manifest not found: {spec_path}"
        )

    poses_spec = json.loads(spec_path.read_text(encoding="utf-8"))
    with structure.StructureReader(str(complex_path)) as reader:
        sts = list(reader)
    if not sts:
        raise ValueError(f"FATAL: No structures found in {complex_path}")
    st = sts[0]
    for next_st in sts[1:]:
        st.extend(next_st)

    for idx, item in enumerate(poses_spec):
        for req_k in ("res_name", "pose_name", "chain_id", "resnum", "is_ion"):
            if req_k not in item:
                raise KeyError(
                    f"FATAL: Required key '{req_k}' missing in {spec_path} entry {idx}!"
                )
        if bool(item["is_ion"]):
            continue

        res_clean = str(item["res_name"]).strip().upper()
        pose_name = str(item["pose_name"])
        matched_res = _locate_heterogen_residue(
            st=st,
            res_clean=res_clean,
            pose_name=pose_name,
            req_chain=item["chain_id"],
            req_resnum=item["resnum"],
            source_name=complex_path.name,
        )

        orig_chain = matched_res.chain
        orig_resnum = matched_res.resnum
        orig_pdbres = matched_res.pdbres
        atoms = [a.index for a in matched_res.atom]

        mapped_sdf = mapped_dir / f"mapped_het_{idx}.sdf"
        if not mapped_sdf.exists() or mapped_sdf.stat().st_size == 0:
            raise FileNotFoundError(
                f"FATAL: Transferred canonical heterogen SDF missing for '{res_clean}' ({pose_name}): {mapped_sdf}"
            )
        mapped_het = structure.StructureReader.read(str(mapped_sdf))
        if len(mapped_het.molecule) != 1:
            raise ValueError(
                f"FATAL: Transferred heterogen '{res_clean}' ({pose_name}) resolved to {len(mapped_het.molecule)} molecules!"
            )
        for atom_obj in mapped_het.atom:
            atom_obj.chain = orig_chain
            atom_obj.resnum = orig_resnum
            atom_obj.pdbres = orig_pdbres

        st.deleteAtoms(atoms)
        st.extend(mapped_het)

    prepped_in_path = Path("complex_epik_ready.mae").resolve()
    st.write(str(prepped_in_path))

    prep_cmd = get_tool("prepwizard") + [
        "-fix",
        "-fillsidechains",
        "-rehtreat",
        "-noepik",
        "-propka_pH",
        str(float(args.target_ph)),
        "-rmsd",
        str(float(args.min_rmsd)),
        "-preserve_st_titles",
        "-NOJOBID",
    ]
    if args.cap_termini:
        prep_cmd.append("-captermini")

    prep_cmd.extend([str(prepped_in_path), str(out_path)])
    run_schrodinger_cmd(prep_cmd, env=env, job_name="prepwizard")

    if not out_path.exists() or out_path.stat().st_size == 0:
        raise FileNotFoundError(
            f"FATAL: PrepWizard output deliverable missing: {out_path}"
        )


def cmd_apply_membrane(args: argparse.Namespace) -> None:
    st = structure.StructureReader.read(args.input)
    info_path = Path(args.info)
    if not info_path.exists():
        raise FileNotFoundError(
            f"FATAL: Membrane info file {args.info} not found."
        )

    content = info_path.read_text(encoding="utf-8").strip()
    if not content:
        raise ValueError(f"FATAL: Membrane info file {args.info} is empty.")

    if content.startswith("{"):
        parsed = json.loads(content)
        if "thickness" not in parsed:
            raise KeyError(
                f"FATAL: 'thickness' key missing in membrane JSON {args.info}"
            )
        thickness = float(parsed["thickness"])
    else:
        thickness = float(content)

    half_t = thickness / 2.0
    st.property["r_psp_Memb1_x"] = 0.0
    st.property["r_psp_Memb1_y"] = 0.0
    st.property["r_psp_Memb1_z"] = -half_t
    st.property["r_psp_Memb2_x"] = 0.0
    st.property["r_psp_Memb2_y"] = 0.0
    st.property["r_psp_Memb2_z"] = half_t
    st.property["r_psp_Prime_Membrane_Thickness"] = thickness
    st.property["r_psp_Prime_Membrane_Buffer"] = 2.5
    st.write(args.output)


def cmd_split_prepared(args: argparse.Namespace) -> None:
    with structure.StructureReader(args.complex_mae) as reader:
        sts = list(reader)
    if not sts:
        raise ValueError(f"FATAL: No structures found in {args.complex_mae}")
    st = sts[0]
    for next_st in sts[1:]:
        st.extend(next_st)

    spec_path = Path(args.poses_spec_json)
    if not spec_path.exists():
        raise FileNotFoundError(
            f"FATAL: Pose specification manifest not found: {spec_path}"
        )

    poses_spec = json.loads(spec_path.read_text(encoding="utf-8"))
    extracted_records = []
    holo_st_for_pv = st.copy()
    holo_lig_st: structure.Structure | None = None
    holo_lig_atoms: list[int] = []

    for item in poses_spec:
        res_clean = str(item["res_name"]).strip().upper()
        pose_name = str(item["pose_name"])
        inchikey = str(item["inchikey"])
        is_lig = bool(item["is_ligand"]) if "is_ligand" in item else False
        is_ion = bool(item["is_ion"]) if "is_ion" in item else False
        req_chain = item["chain_id"] if "chain_id" in item else None
        req_resnum = item["resnum"] if "resnum" in item else None

        candidate_residues = [
            r for r in st.residue if r.pdbres.strip().upper() == res_clean
        ]
        if not candidate_residues:
            avail = sorted(list(set(r.pdbres.strip().upper() for r in st.residue)))
            raise ValueError(
                f"FATAL: Residue '{res_clean}' for pose '{pose_name}' not found! Available: {avail}"
            )

        matched_res = None
        if req_resnum is not None:
            for r in candidate_residues:
                if r.resnum == int(req_resnum) and (
                    not req_chain or r.chain.strip() == str(req_chain).strip()
                ):
                    matched_res = r
                    break
            if matched_res is None:
                raise ValueError(
                    f"FATAL: Residue '{res_clean}' at {req_chain}:{req_resnum} for pose '{pose_name}' "
                    f"not found in prepared complex {args.complex_mae}!"
                )
        else:
            if len(candidate_residues) != 1:
                raise ValueError(
                    f"FATAL: Ambiguous residue '{res_clean}' ({len(candidate_residues)} copies) without resnum "
                    f"for pose '{pose_name}' in prepared complex {args.complex_mae}!"
                )
            matched_res = candidate_residues[0]

        atoms = [a.index for a in matched_res.atom]
        pose_st = st.extract(atoms)
        if len(pose_st.molecule) > 1:
            raise ValueError(
                f"FATAL: Residue '{res_clean}' resolves to {len(pose_st.molecule)} disconnected molecules!"
            )

        if not is_ion:
            pose_st = reorder_structure_for_update_groups(pose_st)

        if is_lig:
            holo_lig_res = _locate_heterogen_residue(
                st=holo_st_for_pv,
                res_clean=res_clean,
                pose_name=pose_name,
                req_chain=req_chain,
                req_resnum=req_resnum,
                source_name=str(args.complex_mae),
            )
            holo_lig_atoms = [a.index for a in holo_lig_res.atom]
            lig_copy = pose_st.copy()
            lig_copy.title = pose_name
            lig_copy.property["s_m_title"] = pose_name
            holo_lig_st = lig_copy

        pose_st.title = res_clean
        pose_dir = Path("substances") / inchikey / "poses" / pose_name
        pose_dir.mkdir(parents=True, exist_ok=True)
        out_sdf = pose_dir / f"{res_clean}_pose.sdf"
        out_mae = pose_dir / f"{res_clean}_pose.mae"
        pose_st.write(str(out_sdf))
        pose_st.write(str(out_mae))

        st.deleteAtoms(atoms)
        extracted_records.append(
            {
                "pose_name": pose_name,
                "res_name": res_clean,
                "inchikey": inchikey,
                "charge": int(pose_st.formal_charge),
                "sdf": str(out_sdf),
                "mae": str(out_mae),
                "is_ligand": is_lig,
                "is_ion": is_ion,
            }
        )

    st.write(args.out_receptor_mae)
    st.write(args.out_receptor_pdb)

    if args.out_holo_pv and holo_lig_st is not None and holo_lig_atoms:
        holo_st_for_pv.deleteAtoms(holo_lig_atoms)
        holo_st_for_pv.property["b_glide_receptor"] = 1
        with structure.StructureWriter(args.out_holo_pv) as pv_writer:
            pv_writer.append(holo_st_for_pv)
            pv_writer.append(holo_lig_st)

    Path(args.out_manifest).write_text(
        json.dumps(extracted_records, indent=2), encoding="utf-8"
    )
    receipt_lines = [
        f"{r['pose_name']}\t{r['inchikey']}\t{r['res_name']}\t{r['charge']}\t{r['sdf']}\t{r['mae']}"
        for r in extracted_records
    ]
    Path(args.out_receipt).write_text("\n".join(receipt_lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unified Schrödinger Receptor Preparation Worker"
    )
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    p_ext = subparsers.add_parser("extract_complex")
    p_ext.add_argument("--input", required=True)
    p_ext.add_argument("--frame_index", type=int, default=1)
    p_ext.add_argument("--out_pure_protein", default="")
    p_ext.add_argument("--out_complex_mae", required=True)

    p_ori = subparsers.add_parser("orient_complex")
    p_ori.add_argument("--raw_protein", required=True)
    p_ori.add_argument("--oriented_protein", required=True)
    p_ori.add_argument("--complex_mae", required=True)
    p_ori.add_argument("--out_complex_mae", required=True)

    p_eh = subparsers.add_parser("extract_heterogens")
    p_eh.add_argument("--complex_mae", required=True)
    p_eh.add_argument("--poses_spec_json", required=True)
    p_eh.add_argument("--out_dir", required=True)

    p_pw = subparsers.add_parser("prepwizard")
    p_pw.add_argument("--complex_mae", required=True)
    p_pw.add_argument("--poses_spec_json", required=True)
    p_pw.add_argument("--mapped_dir", required=True)
    p_pw.add_argument("--out_mae", required=True)
    p_pw.add_argument("--target_ph", required=True)
    p_pw.add_argument("--min_rmsd", required=True)
    p_pw.add_argument("--cap_termini", action="store_true")

    p_mem = subparsers.add_parser("apply_membrane")
    p_mem.add_argument("--input", required=True)
    p_mem.add_argument("--info", required=True)
    p_mem.add_argument("--output", required=True)

    p_spl = subparsers.add_parser("split_prepared")
    p_spl.add_argument("--complex_mae", required=True)
    p_spl.add_argument("--poses_spec_json", required=True)
    p_spl.add_argument("--out_receptor_mae", required=True)
    p_spl.add_argument("--out_receptor_pdb", required=True)
    p_spl.add_argument("--out_holo_pv", default="")
    p_spl.add_argument("--out_manifest", default="extracted_poses.json")
    p_spl.add_argument("--out_receipt", default="prep_poses_receipt.tsv")

    args = parser.parse_args()
    if args.subcommand == "extract_complex":
        cmd_extract_complex(args)
    elif args.subcommand == "orient_complex":
        cmd_orient_complex(args)
    elif args.subcommand == "extract_heterogens":
        cmd_extract_heterogens(args)
    elif args.subcommand == "prepwizard":
        cmd_prepwizard(args)
    elif args.subcommand == "apply_membrane":
        cmd_apply_membrane(args)
    elif args.subcommand == "split_prepared":
        cmd_split_prepared(args)


if __name__ == "__main__":
    main()
