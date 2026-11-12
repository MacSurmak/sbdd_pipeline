"""
=========================================================================================
PACKAGE: workers.schrodinger
=========================================================================================
ARCHITECTURAL BOUNDARY & RUNTIME ISOLATION:
  Every module in `workers.schrodinger` imports proprietary `schrodinger.structure` or
  invokes Schrödinger binaries (`prepwizard`, `ligprep`, `glide`, `prime_mmgbsa`,
  `structconvert`). By architectural law, these modules are NEVER imported by the
  system Conda runtime (`sbdd_cluster_env`); they are executed exclusively as isolated
  processes inside the Schrödinger Apptainer container (`/opt/containers/bin/schrodinger`).
=========================================================================================
"""
