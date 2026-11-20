#!/usr/bin/env python3
"""
=========================================================================================
MODULE: workers.schrodinger.epik_states
=========================================================================================
ARCHITECTURAL ROLE:
  Enumerates physiological aqueous protonation and tautomer microstates strictly once
  per abstract Substance from its canonical 2D isomeric SMILES (`Substance.smiles`)
  inside the isolated Schrodinger Apptainer container.
  Guarantees frame-order invariance, equal treatment of ligands and cofactors, and
  deterministic Boltzmann state population accounting.
=========================================================================================
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Final
from rdkit import Chem
from schrodinger import structure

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

RT_298_KCAL_MOL: Final[float] = 0.001987204 * 298.15


def _compute_canonical_state_identity(
    sdf_path: Path,
) -> tuple[str, str, int]:
    """
    Computes exact `(state_hash, isomeric_smiles, formal_charge)` matching
    `core.chem.identity.get_microstate_identity` on an all-atom protonated SDF.
    """
    suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=False)
    mol = next((m for m in suppl if m is not None), None)
    if mol is None:
        raise ValueError(f"FATAL: Failed to parse Epik state SDF: {sdf_path}")
    mol.UpdatePropertyCache(strict=False)
    Chem.SanitizeMol(mol)
    mol_canon = Chem.AddHs(mol)
    Chem.AssignStereochemistry(
        mol_canon, force=True, cleanIt=True, flagPossibleStereoCenters=True
    )
    isomeric_smiles = Chem.MolToSmiles(mol_canon, isomericSmiles=True, canonical=True)
    state_hash = hashlib.sha256(isomeric_smiles.encode("utf-8")).hexdigest()[:12]
    formal_charge = int(Chem.GetFormalCharge(mol_canon))
    return state_hash, isomeric_smiles, formal_charge


def _extract_state_penalty(st: structure.Structure, res_name: str) -> float:
    """Extracts and validates finite `r_epik_State_Penalty` from an Epik output CT."""
    if (
        "r_epik_State_Penalty" not in st.property
        or st.property["r_epik_State_Penalty"] is None
    ):
        raise KeyError(
            f"FATAL: Missing 'r_epik_State_Penalty' property in Epik output for '{res_name}'!"
        )
    pen_val = float(st.property["r_epik_State_Penalty"])
    if not math.isfinite(pen_val) or pen_val < -1e-4:
        raise ValueError(
            f"FATAL: Unphysical 'r_epik_State_Penalty' ({pen_val}) in Epik output for '{res_name}'!"
        )
    return max(0.0, pen_val)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Enumerate aqueous Epik microstates once per Substance from 2D SMILES"
    )
    parser.add_argument("--spec_json", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--out_receipt", default="epik_states_receipt.tsv")
    parser.add_argument("--target_ph", type=float, required=True)
    parser.add_argument("--ph_tolerance", type=float, required=True)
    parser.add_argument("--max_states", type=int, required=True)
    args = parser.parse_args()

    spec_path = Path(args.spec_json).resolve()
    if not spec_path.exists() or spec_path.stat().st_size == 0:
        raise FileNotFoundError(f"FATAL: Substance Epik spec JSON missing: {spec_path}")

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    for req_k in ("inchikey", "name", "res_name", "smiles"):
        if req_k not in spec or not str(spec[req_k]).strip():
            raise KeyError(
                f"FATAL: Required key '{req_k}' missing or empty in {spec_path}!"
            )

    inchikey = str(spec["inchikey"]).strip()
    sub_name = str(spec["name"]).strip()
    res_name = str(spec["res_name"]).strip().upper()
    smiles = str(spec["smiles"]).strip()

    in_smi = Path("input_substance.smi").resolve()
    in_smi.write_text(f"{smiles} {res_name}\n", encoding="utf-8")
    out_mae = Path("epik_states.mae").resolve()

    env = resolve_schrodinger_jobdb_env()
    run_schrodinger_cmd(
        get_tool("epik")
        + [
            "-ph",
            str(float(args.target_ph)),
            "-pht",
            str(float(args.ph_tolerance)),
            "-ms",
            str(int(args.max_states)),
            "-ismi",
            str(in_smi),
            "-omae",
            str(out_mae),
            "-NOJOBID",
        ],
        env=env,
        job_name=f"epik_{res_name}",
    )

    if not out_mae.exists() or out_mae.stat().st_size == 0:
        raise FileNotFoundError(
            f"FATAL: Aqueous Epik produced no output for substance '{sub_name}' ({inchikey})!"
        )

    with structure.StructureReader(str(out_mae)) as reader:
        raw_sts = list(reader)
    if not raw_sts:
        raise ValueError(
            f"FATAL: Epik returned zero microstates for substance '{sub_name}' ({inchikey})!"
        )

    dedup_by_hash: dict[str, tuple[float, int, str, structure.Structure]] = {}
    for idx, st in enumerate(raw_sts):
        if len(st.molecule) != 1:
            raise ValueError(
                f"FATAL: Epik state #{idx + 1} for '{sub_name}' resolved to {len(st.molecule)} disconnected molecules!"
            )
        reordered = reorder_structure_for_update_groups(st.copy())
        reordered.title = res_name
        pen = _extract_state_penalty(reordered, res_name)

        tmp_sdf = Path(f"tmp_epik_{idx}.sdf").resolve()
        reordered.write(str(tmp_sdf))
        state_hash, iso_smi, formal_q = _compute_canonical_state_identity(tmp_sdf)
        tmp_sdf.unlink(missing_ok=True)

        if state_hash not in dedup_by_hash or pen < dedup_by_hash[state_hash][0]:
            dedup_by_hash[state_hash] = (pen, formal_q, iso_smi, reordered)

    ordered_entries = sorted(
        dedup_by_hash.items(), key=lambda kv: (kv[1][0], kv[0])
    )
    min_pen = ordered_entries[0][1][0]
    raw_weights = [
        math.exp(-(entry[1][0] - min_pen) / RT_298_KCAL_MOL)
        for entry in ordered_entries
    ]
    sum_w = sum(raw_weights)
    if sum_w <= 0.0 or not math.isfinite(sum_w):
        raise ValueError(
            f"FATAL: Non-finite Boltzmann partition sum for substance '{sub_name}'!"
        )

    outdir_abs = Path(args.outdir).resolve()
    receipt_lines: list[str] = []

    for (state_hash, (pen, formal_q, iso_smi, st_obj)), w_val in zip(
        ordered_entries, raw_weights
    ):
        pop_pct = round((100.0 * w_val) / sum_w, 2)
        rel_dir = Path("substances") / inchikey / "states" / state_hash
        rel_dir.mkdir(parents=True, exist_ok=True)
        rel_sdf = rel_dir / f"{res_name}_state.sdf"
        st_obj.write(str(rel_sdf))

        abs_sdf = outdir_abs / rel_sdf
        receipt_lines.append(
            f"{inchikey}\t{state_hash}\t{formal_q}\t{pen:.4f}\t{pop_pct:.2f}\t{iso_smi}\t{abs_sdf}"
        )

    Path(args.out_receipt).write_text(
        "\n".join(receipt_lines) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
