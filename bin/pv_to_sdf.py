"""
Extracts docked ligand poses from Pose Viewer MAE to a multi-conformation SDF.
"""

import argparse
import os
from rdkit import Chem, RDLogger
from schrodinger import structure


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pv", required=True, help="Input _pv.maegz file")
    parser.add_argument("--sdf", required=True, help="Output .sdf file")
    parser.add_argument(
        "--max_poses", type=int, default=10, help="Maximum poses per ligand to export"
    )
    args = parser.parse_args()

    with (
        structure.StructureReader(args.pv) as reader,
        structure.StructureWriter(args.sdf) as writer,
    ):
        for i, st in enumerate(reader):
            is_rec_prop = (
                "b_glide_receptor" in st.property
                and st.property["b_glide_receptor"] == 1
            )
            if i == 0 and (is_rec_prop or st.atom_total > 500):
                continue
            writer.append(st)

    # Structurally normalize the SDF via RDKit to ensure proper 3D MDL V2000 headers
    RDLogger.DisableLog("rdApp.*")
    suppl = Chem.SDMolSupplier(args.sdf, removeHs=False, sanitize=False)
    tmp_sdf = f"{args.sdf}.tmp"
    with Chem.SDWriter(tmp_sdf) as w:
        w.SetForceV3000(False)
        for m in suppl:
            if m is not None:
                w.write(m)
    os.replace(tmp_sdf, args.sdf)


if __name__ == "__main__":
    main()
