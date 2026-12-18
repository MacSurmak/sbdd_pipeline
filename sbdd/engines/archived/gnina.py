#!/usr/bin/env python3
"""
ARCHIVED LEGACY WORKER: GNINA 3D-CNN pose rescorer and local BFGS minimizer.
Retained strictly for historical reference in `sbdd/engines/archived/` with zero
imports or runtime references in SBDD v2 core.
"""

import argparse
import logging
import os
from pathlib import Path
import subprocess
from typing import Final

_LOGGER: Final[logging.Logger] = logging.getLogger(__name__)
from rdkit import Chem

from sbdd.domain.chem.isomorphism import transfer_coordinates_to_template
from sbdd.domain.chem.sdf import extract_mol_title, read_all_sdf_mols

_GNINA_TIMEOUT_S: Final[int] = 14400
_PRESERVED_TAGS: Final[tuple[str, ...]] = (
    "unidock_vina_score",
    "unidock_raw_vina_score",
    "unidock_epik_penalty",
    "r_epik_State_Penalty",
    "minimizedAffinity",
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Archived GNINA 3D-CNN Pose Rescorer")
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
    return parser.parse_args()


def _build_gnina_cmd(args: argparse.Namespace) -> list[str]:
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
    return cmd


def _merge_rescored_poses(
    ligand_path: str,
    out_sdf: str,
    *,
    rescore_mode: str,
    max_poses: int,
) -> None:
    in_mols = read_all_sdf_mols(Path(ligand_path), sanitize=False)
    out_mols = read_all_sdf_mols(Path(out_sdf), sanitize=False)
    if len(in_mols) != len(out_mols):
        raise ValueError(
            f"FATAL: Pose count mismatch during GNINA rescoring of {ligand_path}: "
            f"input={len(in_mols)}, output={len(out_mols)}!"
        )

    grouped_by_title: dict[str, list[Chem.Mol]] = {}
    for idx, (orig_m, sc_m) in enumerate(zip(in_mols, out_mols, strict=True), start=1):
        if rescore_mode == "minimize":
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

        preserved_tags = {
            tag_key: final_m.GetProp(tag_key)
            for tag_key in _PRESERVED_TAGS
            if final_m.HasProp(tag_key)
        }
        for prop in sc_m.GetPropNames():
            final_m.SetProp(prop, sc_m.GetProp(prop))
        for tag_key, tag_val in preserved_tags.items():
            final_m.SetProp(tag_key, tag_val)

        title = extract_mol_title(final_m) or f"mol_{idx}"
        grouped_by_title.setdefault(title, []).append(final_m)

    tmp_sdf = f"{out_sdf}.tmp"
    pose_count = 0
    with Chem.SDWriter(tmp_sdf) as writer:
        writer.SetForceV3000(False)
        for sub_mols in grouped_by_title.values():
            for m_out in sub_mols[:max_poses]:
                writer.write(m_out)
                pose_count += 1

    if pose_count == 0:
        raise ValueError(
            f"FATAL: Zero poses processed during GNINA rescoring of {ligand_path}!"
        )
    os.replace(tmp_sdf, out_sdf)


def main() -> None:
    args = _parse_args()
    ref = Path(args.ref_ligand)
    if not ref.exists() or ref.stat().st_size == 0:
        raise FileNotFoundError(
            f"FATAL: Reference ligand missing or empty: {args.ref_ligand}"
        )

    cmd = _build_gnina_cmd(args)
    _LOGGER.info("Exec: %s", " ".join(cmd))
    with Path(args.out_log).open("w", encoding="utf-8") as f:
        res = subprocess.run(
            cmd,
            stdout=f,
            stderr=subprocess.STDOUT,
            check=False,
            env=os.environ.copy(),
            timeout=_GNINA_TIMEOUT_S,
        )

    if res.returncode != 0:
        log_path = Path(args.out_log)
        log_content = (
            log_path.read_text(encoding="utf-8", errors="ignore")
            if log_path.exists()
            else ""
        )
        _LOGGER.error(
            "GNINA rescoring failed with exit code %d!\n%s",
            res.returncode,
            log_content,
        )
        raise RuntimeError(
            f"FATAL: GNINA rescoring failed with exit code {res.returncode}!\n{log_content}"
        )

    _merge_rescored_poses(
        args.ligand,
        args.out_sdf,
        rescore_mode=args.rescore_mode,
        max_poses=int(args.max_poses),
    )


if __name__ == "__main__":
    main()
