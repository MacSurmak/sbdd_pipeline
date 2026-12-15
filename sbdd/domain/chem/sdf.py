"""
=========================================================================================
MODULE: sbdd.domain.chem.sdf
=========================================================================================
ARCHITECTURAL ROLE & DRY CONSOLIDATION:
  Provides the Single Source of Truth for reading, validating, and writing MDL V2000 SDF
  files, resolving molecule titles (`_Name` vs `s_m_title`), and extracting numeric SD
  properties across all docking, parametrization, and MD setup workers.

FAIL-FAST CONTRACT:
  1. Missing or zero-byte input files immediately raise `FileNotFoundError`.
  2. Any `None` (unparseable) molecule record inside a multi-molecule SDF immediately
     raises `ValueError` with the exact 1-based record index.
  3. All output SDFs are written with `SetForceV3000(False)` to guarantee compatibility
     with AmberTools `antechamber`, `parmchk2`, and legacy C/Fortran parsers.
=========================================================================================
"""

import os
from pathlib import Path
from typing import Sequence
from rdkit import Chem, RDLogger

getattr(RDLogger, "DisableLog")("rdApp.*")


def extract_mol_title(mol: Chem.Mol) -> str:
    """
    Deterministically extracts the canonical title of an RDKit molecule from either
    the standard MDL header (`_Name`) or the Maestro property tag (`s_m_title`).
    Returns an empty string if neither is present.
    """
    if mol.HasProp("_Name"):
        name_val = mol.GetProp("_Name").strip()
        if name_val:
            return name_val
    if mol.HasProp("s_m_title"):
        sm_val = mol.GetProp("s_m_title").strip()
        if sm_val:
            return sm_val
    return ""


def read_first_sdf_mol(sdf_path: Path, sanitize: bool) -> Chem.Mol:
    """
    Reads and returns the first molecule from an SDF file with strict Fail-Fast
    verification of file existence, non-zero size, and chemical validity.
    """
    resolved = sdf_path.resolve()
    if not resolved.exists() or resolved.stat().st_size == 0:
        raise FileNotFoundError(
            f"FATAL: SDF file is missing or empty on disk: {resolved}"
        )

    suppl = Chem.SDMolSupplier(str(resolved), removeHs=False, sanitize=False)
    mol = next((m for m in suppl if m is not None), None)
    if mol is None:
        raise ValueError(
            f"FATAL: Could not parse a valid molecular structure from SDF: {resolved}"
        )

    mol.UpdatePropertyCache(strict=False)
    if sanitize:
        Chem.SanitizeMol(mol)
    return mol


def read_all_sdf_mols(sdf_path: Path, sanitize: bool) -> list[Chem.Mol]:
    """
    Reads all molecule records from a multi-conformer/multi-substance SDF file.
    Strictly crashes if any record in the stream is corrupted (`mol is None`) or if
    the file contains zero molecules.
    """
    resolved = sdf_path.resolve()
    if not resolved.exists() or resolved.stat().st_size == 0:
        raise FileNotFoundError(
            f"FATAL: SDF file is missing or empty on disk: {resolved}"
        )

    mols: list[Chem.Mol] = []
    suppl = Chem.SDMolSupplier(str(resolved), removeHs=False, sanitize=False)
    for idx, mol in enumerate(suppl, start=1):
        if mol is None:
            raise ValueError(
                f"FATAL: Corrupted molecule record at 1-based index {idx} in {resolved}!"
            )
        mol.UpdatePropertyCache(strict=False)
        if sanitize:
            Chem.SanitizeMol(mol)
        mols.append(mol)

    if not mols:
        raise ValueError(f"FATAL: Zero molecules found in SDF file: {resolved}")
    return mols


def write_v2000_sdf(sdf_path: Path, mols: Sequence[Chem.Mol]) -> None:
    """
    Atomically writes a sequence of RDKit molecules to `sdf_path` in strict MDL V2000
    format (`SetForceV3000(False)`), verifying that the resulting file is non-empty.
    """
    if not mols:
        raise ValueError(
            f"FATAL: Attempted to write empty molecule sequence to {sdf_path}!"
        )

    resolved = sdf_path.resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = resolved.with_name(f".{resolved.name}.tmp")

    with Chem.SDWriter(str(tmp_path)) as writer:
        writer.SetForceV3000(False)
        for mol in mols:
            if mol is None:
                raise ValueError(
                    f"FATAL: Encountered None molecule while writing {resolved}!"
                )
            writer.write(mol)

    os.replace(tmp_path, resolved)
    if not resolved.exists() or resolved.stat().st_size == 0:
        raise RuntimeError(
            f"FATAL: Failed to write non-empty V2000 SDF file at {resolved}!"
        )


def normalize_sdf_to_v2000(sdf_path: Path) -> int:
    """
    Normalizes an existing SDF file in-place to ensure clean 3D MDL V2000 headers.
    Returns the total number of normalized molecules.
    """
    mols = read_all_sdf_mols(sdf_path, sanitize=False)
    write_v2000_sdf(sdf_path, mols)
    return len(mols)


def parse_mol_float_property(
    mol: Chem.Mol, candidate_tags: Sequence[str]
) -> float | None:
    """
    Case-insensitively searches `mol` properties for the first matching tag in
    `candidate_tags` and parses its first whitespace-delimited token as a float.
    Returns `None` if none of the candidate tags exist or if the value is 'nan'.
    """
    prop_map = {p.strip().lower(): p for p in mol.GetPropNames()}
    for cand in candidate_tags:
        c_low = cand.strip().lower()
        if c_low in prop_map:
            raw = mol.GetProp(prop_map[c_low]).strip()
            if raw and raw.lower() != "nan":
                return float(raw.split()[0])
    return None
