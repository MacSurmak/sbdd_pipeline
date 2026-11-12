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
from core.chem.formats.sdf import extract_mol_title, parse_mol_float_property
from core.chem.isomorphism import transfer_coordinates_to_template

RDLogger.DisableLog("rdApp.*")


def _rank_and_trim_substance_poses(
    mols: list[Chem.Mol], max_poses: int
) -> list[Chem.Mol]:
    """
    =====================================================================================
    INTRA-SUBSTANCE MULTI-CRITERIA POSE RANKING (ZERO CLUSTERING / ZERO MAGIC WEIGHTS):
    =====================================================================================
    Given all candidate conformations of a single substance (e.g. 48 poses across 3
    LigPrep protomers), ranks them by the equal-weighted average of normalized ranks
    within this substance across:
      1. Physical Energy (`r_i_docking_score` / `unidock_vina_score`, ascending)
      2. 3D-CNN Pose Validity (`CNNscore`, descending)
      3. 3D-CNN Affinity (`CNNaffinity`, descending)
    Retains the top `max_poses` (e.g. 16) conformations and numbers them 1..max_poses.
    =====================================================================================
    """
    n_mols = len(mols)
    if n_mols <= 1:
        if n_mols == 1:
            mols[0].SetProp("unidock_mode_rank", "1")
        return mols

    energies: list[float] = []
    cnn_scores: list[float] = []
    cnn_affs: list[float] = []

    for m in mols:
        e_val = parse_mol_float_property(
            m,
            (
                "r_i_docking_score",
                "docking_score",
                "r_i_glide_gscore",
                "unidock_vina_score",
                "minimizedAffinity",
                "affinity",
            ),
        )
        c_sc = parse_mol_float_property(m, ("CNNscore",))
        c_af = parse_mol_float_property(m, ("CNNaffinity",))
        energies.append(e_val if e_val is not None else float("inf"))
        cnn_scores.append(c_sc if c_sc is not None else -float("inf"))
        cnn_affs.append(c_af if c_af is not None else -float("inf"))

    # Compute 0..1 fractional ranks (1.0 = best) for each axis
    e_order = sorted(range(n_mols), key=lambda i: energies[i])
    c_sc_order = sorted(range(n_mols), key=lambda i: cnn_scores[i], reverse=True)
    c_af_order = sorted(range(n_mols), key=lambda i: cnn_affs[i], reverse=True)

    e_rank = [0.0] * n_mols
    c_sc_rank = [0.0] * n_mols
    c_af_rank = [0.0] * n_mols
    denom = float(max(1, n_mols - 1))

    for pos, idx in enumerate(e_order):
        e_rank[idx] = 1.0 - (float(pos) / denom)
    for pos, idx in enumerate(c_sc_order):
        c_sc_rank[idx] = 1.0 - (float(pos) / denom)
    for pos, idx in enumerate(c_af_order):
        c_af_rank[idx] = 1.0 - (float(pos) / denom)

    combined_order = sorted(
        range(n_mols),
        key=lambda i: (
            -(0.5 * e_rank[i] + 0.25 * c_sc_rank[i] + 0.25 * c_af_rank[i]),
            energies[i],
        ),
    )

    limit = max_poses if max_poses > 0 else n_mols
    selected: list[Chem.Mol] = []
    for rank_i, idx in enumerate(combined_order[:limit], start=1):
        mol_item = mols[idx]
        mol_item.SetProp("unidock_mode_rank", str(rank_i))
        selected.append(mol_item)
    return selected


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
    parser.add_argument("--max_poses", type=int, default=16)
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
            ranked_mols = _rank_and_trim_substance_poses(
                sub_mols, int(args.max_poses)
            )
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
