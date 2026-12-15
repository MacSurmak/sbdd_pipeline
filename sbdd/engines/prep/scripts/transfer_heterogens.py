#!/usr/bin/env python3
"""
=========================================================================================
MODULE: workers.amber.transfer_heterogens
=========================================================================================
ARCHITECTURAL ROLE:
  Thin Conda-runtime CLI bridge that delegates experimental 3D heavy-atom coordinate
  transfer onto canonical Epik SubstanceState graphs strictly to the Single Source of
  Truth `core.chem.isomorphism.transfer_coordinates_to_template`.
  Preserves strict runtime isolation between system Conda and the Schrodinger container.
=========================================================================================
"""

import argparse
import json
from pathlib import Path
from sbdd.domain.chem.isomorphism import transfer_coordinates_to_template
from sbdd.domain.chem.sdf import read_first_sdf_mol, write_v2000_sdf


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Transfer native 3D heterogen coordinates onto canonical Epik state graphs"
    )
    parser.add_argument("--poses_spec_json", required=True)
    parser.add_argument("--raw_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--state_sdfs", nargs="*", default=[])
    args = parser.parse_args()

    spec_path = Path(args.poses_spec_json).resolve()
    if not spec_path.exists() or spec_path.stat().st_size == 0:
        raise FileNotFoundError(
            f"FATAL: Pose specification manifest not found: {spec_path}"
        )

    raw_dir = Path(args.raw_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    staged_sdfs: list[Path] = []
    for raw_tok in args.state_sdfs:
        for tok in str(raw_tok).split():
            t_clean = tok.strip()
            if t_clean:
                p_sdf = Path(t_clean).resolve()
                if not p_sdf.exists() or p_sdf.stat().st_size == 0:
                    raise FileNotFoundError(
                        f"FATAL: Staged state template SDF missing or empty: {p_sdf}"
                    )
                staged_sdfs.append(p_sdf)

    poses_spec = json.loads(spec_path.read_text(encoding="utf-8"))
    for idx, item in enumerate(poses_spec):
        if bool(item["is_ion"]):
            continue

        raw_het_sdf = raw_dir / f"raw_het_{idx}.sdf"
        if not raw_het_sdf.exists() or raw_het_sdf.stat().st_size == 0:
            raise FileNotFoundError(
                f"FATAL: Extracted native heterogen SDF missing: {raw_het_sdf}"
            )

        if "state_sdf_idx" not in item or item["state_sdf_idx"] is None:
            raise KeyError(
                f"FATAL: Required key 'state_sdf_idx' missing in {spec_path} entry {idx}!"
            )
        st_idx = int(item["state_sdf_idx"])
        if st_idx < 0 or st_idx >= len(staged_sdfs):
            raise IndexError(
                f"FATAL: state_sdf_idx={st_idx} out of range for {len(staged_sdfs)} staged state SDFs!"
            )

        tmpl_mol = read_first_sdf_mol(staged_sdfs[st_idx], sanitize=True)
        src_mol = read_first_sdf_mol(raw_het_sdf, sanitize=False)
        mapped_mol = transfer_coordinates_to_template(
            template_mol=tmpl_mol,
            source_mol=src_mol,
            relax_missing_hydrogens=True,
        )
        write_v2000_sdf(out_dir / f"mapped_het_{idx}.sdf", [mapped_mol])


if __name__ == "__main__":
    main()
