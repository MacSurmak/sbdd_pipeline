"""
=========================================================================================
PACKAGE: workers
=========================================================================================
ARCHITECTURAL ROLE & DISTRIBUTED EXECUTION CONTRACT:
  Contains all atomic computational worker scripts executed by Nextflow processes on
  Slurm compute nodes inside node-local scratch (`$SLURM_TMPDIR`).

MODULAR ORGANIZATION (REPLACING THE FLAT `bin/` DIRECTORY):
  Workers are strictly partitioned by physical domain and runtime environment:
    - `workers.param`: Quantum chemistry (ORCA 6), RESP charge symmetrization, and
      small-molecule force-field builders (OpenFF Sage SMIRNOFF, AmberTools GAFF2).
    - `workers.amber`: PDB biopolymer standardization, holo/apo complex assembly,
      tLEaP topology compilation, and ParmEd AMBER-to-GROMACS conversion.
    - `workers.membrane`: PPM 3.0 planar bilayer orientation, Packmol-Memgen lipid
      packing, and rigid-body molecular de-clashing.
    - `workers.gromacs`: MDP protocol generation, index/restraint construction,
      monolithic equilibration, production MD chunks, PBC cleaning, and gmx_MMPBSA.
    - `workers.schrodinger`: Atomic workers that execute exclusively inside the
      isolated proprietary Schrödinger Apptainer runtime (`/opt/containers/bin/schrodinger`).
    - `workers.docking`: Ligand chunk batching, Uni-Dock GPU sampling, GNINA 3D-CNN
      rescoring, In-Situ RMSD, and 3-axis consensus ranking aggregation.
    - `workers.analysis`: Post-MD trajectory metrics, TICA/PCA+UMAP manifold reduction,
      macro-basin clustering, medoid extraction, MM-PBSA plateau stratification, and
      FES/PyMOL reporting.
    - `workers.heal`: ColabFold + OpenMM surgical loop inpainting.
=========================================================================================
"""
