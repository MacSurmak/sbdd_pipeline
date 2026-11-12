"""
=========================================================================================
PACKAGE: core.chem
=========================================================================================
ARCHITECTURAL ROLE:
  Provides the Single Source of Truth (SSOT) for chemoinformatics, chemical graph
  isomorphism, stereochemical perception, 3D coordinate restoration, pocket bounding-box
  geometry, and molecular file-format I/O (MDL V2000 SDF, Maestro MAE/MAEGZ, AutoDock4 PDBQT).

WHY THIS PACKAGE IS MODULARIZED:
  Previously, chemical identity, graph automorphisms, MAE parsing, and PDBQT torsion-tree
  construction were monolithic and duplicated across worker scripts. Separating them into
  focused submodules (`constants`, `identity`, `isomorphism`, `box`, `ensemble`, and
  `formats.*`) ensures that each physical engine imports only the exact abstractions it
  requires while guaranteeing 100% mathematical consistency across the pipeline.
=========================================================================================
"""
