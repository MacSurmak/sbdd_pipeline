"""
=========================================================================================
PACKAGE: core
=========================================================================================
ARCHITECTURAL ROLE & DESIGN PHILOSOPHY:
  The `core` package is the foundational domain and scientific kernel of the SBDD HPC
  platform. It encapsulates all mathematical, chemoinformatical, relational (3NF SQLite),
  configurational, and process-execution invariants in a single, stateless, reusable layer.

MODULARITY & DEPENDENCY INVARIANTS:
  1. Acyclic Dependency Graph (DAG): `core` lies at the very bottom of the project's
     dependency hierarchy. Both `workers.*` (distributed compute nodes) and `cli.*`
     (master-node orchestration and TUI views) depend on `core.*`, whereas `core.*`
     NEVER imports from `workers.*` or `cli.*`.
  2. Runtime Purity: `core` executes strictly inside the canonical system Conda runtime
     (`/opt/miniforge3/envs/sbdd_cluster_env`) and never imports proprietary container-only
     modules (`schrodinger.*`).
  3. Zero Duplication (DRY): Any constant, file-format parser, graph isomorphism routine,
     database query, or subprocess runner used by more than one module MUST reside in
     `core` so that adding new docking engines, quantum solvers, or analysis pipelines
     requires zero boilerplate duplication.
=========================================================================================
"""
