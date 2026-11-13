#!/usr/bin/env python3
"""
=========================================================================================
MODULE: workers.docking.gnina
=========================================================================================
ARCHITECTURAL ROLE:
  Universal 3D-CNN pose rescorer and local BFGS minimizer (`gnina --score_only` /
  `--minimize`) for both Glide and Uni-Dock pose ensembles. Preserves original topology
  and native energy tags while attaching `CNNscore` and `CNNaffinity`.
=========================================================================================
"""

import argparse
import itertools
import os
from pathlib import Path
import subprocess
import sys
from rdkit import Chem, RDLogger
from core.chem.ensemble import rank_and_trim_sdf_mols
from core.chem.formats.sdf import extract_mol_title
from core.chem.isomorphism import transfer_coordinates_to_template

RDLogger.DisableLog("rdApp.*")


def main() -> None:
    parser = argparse.ArgumentParser(description="Universal GNINA 3D-CNN Pose Rescorer")
    parser.add_argument("mode", choices=["rescore"])
    parser.add_argument("--receptor", required=True)
    parser.add_argument("--ligand", required=True)
    parser.add_argument("--ref_ligand", required=True)
    parser.add_argument("--cpus", type=int, required=True)
    parser.add_argument(
        "--rescore_mode", required=True, choices=["score_only", "minimize"]
    )
    parser.add_argument("--autobox_add", required=True, type=float)
    parser.add_argument("--cnn_model", required=True)
    parser.add_argument("--max_poses", type=int, required=True)
    parser.add_argument("--out_sdf", required=True)
    parser.add_argument("--out_log", required=True)
    args = parser.parse_args()

    ref = Path(args.ref_ligand)
    if not ref.exists() or ref.stat().st_size == 0:
        raise FileNotFoundError(
            f"FATAL: Reference ligand missing or empty: {args.ref_ligand}"
        )

    cmd = [
        "gnina",
        "-r",
        str(args.receptor),
        "-l",
        str(args.ligand),
        "--autobox_ligand",
        str(args.ref_ligand),
        "--autobox_add",
        str(args.autobox_add),
        "--cpu",
        str(args.cpus),
    ]

    if args.rescore_mode == "minimize":
        cmd.extend(["--minimize", "--cnn_scoring", "rescore"])
    else:
        cmd.extend(["--score_only", "--cnn_scoring", "rescore"])

    if args.cnn_model and args.cnn_model != "default":
        cmd.extend(["--cnn", str(args.cnn_model)])

    cmd.extend(["-o", str(args.out_sdf)])

    print(f"Exec: {' '.join(cmd)}", flush=True)
    with open(args.out_log, "w", encoding="utf-8") as f:
        res = subprocess.run(
            cmd,
            stdout=f,
            stderr=subprocess.STDOUT,
            check=False,
            env=os.environ.copy(),
            timeout=14400,
        )

    if res.returncode != 0:
        log_content = (
            Path(args.out_log).read_text(errors="ignore")
            if Path(args.out_log).exists()
            else ""
        )
        print(
            f"FATAL: GNINA rescoring failed with exit code {res.returncode}!\n{log_content}",
            file=sys.stderr,
            flush=True,
        )
        sys.exit(res.returncode)

    in_suppl = Chem.SDMolSupplier(args.ligand, removeHs=False, sanitize=False)
    out_suppl = Chem.SDMolSupplier(args.out_sdf, removeHs=False, sanitize=False)

    grouped_by_title: dict[str, list[Chem.Mol]] = {}
    for idx, (orig_m, sc_m) in enumerate(
        itertools.zip_longest(in_suppl, out_suppl, fillvalue=None), start=1
    ):
        if orig_m is None or sc_m is None:
            raise ValueError(
                f"FATAL: Pose count mismatch or corrupted molecule record at pose index {idx} "
                f"during GNINA rescoring of {args.ligand}!"
            )
        if args.rescore_mode == "minimize":
            orig_m.UpdatePropertyCache(strict=False)
            Chem.SanitizeMol(orig_m)
            final_m = transfer_coordinates_to_template(
                template_mol=orig_m,
                source_mol=sc_m,
                relax_missing_hydrogens=True,
            )
            for p_name in orig_m.GetPropNames():
                final_m.SetProp(p_name, orig_m.GetProp(p_name))
        else:
            final_m = orig_m

        preserved_tags: dict[str, str] = {}
        for tag_key in (
            "unidock_vina_score",
            "unidock_raw_vina_score",
            "unidock_epik_penalty",
            "r_epik_State_Penalty",
            "minimizedAffinity",
        ):
            if final_m.HasProp(tag_key):
                preserved_tags[tag_key] = final_m.GetProp(tag_key)
        for prop in sc_m.GetPropNames():
            final_m.SetProp(prop, sc_m.GetProp(prop))
        for tag_key, tag_val in preserved_tags.items():
            final_m.SetProp(tag_key, tag_val)

        title = extract_mol_title(final_m)
        if not title:
            title = f"mol_{idx}"
        if title not in grouped_by_title:
            grouped_by_title[title] = []
        grouped_by_title[title].append(final_m)

    tmp_sdf = f"{args.out_sdf}.tmp"
    pose_count = 0
    with Chem.SDWriter(tmp_sdf) as w:
        w.SetForceV3000(False)
        for sub_mols in grouped_by_title.values():
            ranked_mols = rank_and_trim_sdf_mols(sub_mols, int(args.max_poses))
            for m_out in ranked_mols:
                w.write(m_out)
                pose_count += 1

    if pose_count == 0:
        raise ValueError(
            f"FATAL: Zero poses processed during GNINA rescoring of {args.ligand}!"
        )

    os.replace(tmp_sdf, args.out_sdf)


if __name__ == "__main__":
    main()
