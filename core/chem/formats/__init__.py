"""
=========================================================================================
PACKAGE: core.chem.formats
=========================================================================================
ARCHITECTURAL ROLE:
  Encapsulates all molecular structure file parsers and writers (MDL V2000 SDF, Maestro
  MAE/MAEGZ, and AutoDock4 PDBQT) behind strict, Fail-Fast, typed interfaces.

DESIGN INVARIANT:
  Worker scripts and CLI commands must never instantiate raw `Chem.SDMolSupplier` or
  `Chem.SDWriter` loops with ad-hoc error handling or V3000 flag omissions. Delegating
  all file I/O to `core.chem.formats` guarantees that every SDF written across the
  entire platform is strictly MDL V2000 compliant (required by AmberTools `antechamber`
  and `parmchk2`) and that every corrupted record triggers an immediate Fail-Fast crash.
=========================================================================================
"""
