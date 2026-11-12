"""
=========================================================================================
PACKAGE: cli.views
=========================================================================================
ARCHITECTURAL ROLE & SEPARATION OF CONCERNS:
  Isolates all terminal user interface (TUI) rendering—Rich tables, 3NF database lineage
  trees, and live UDP telemetry progress bars—from the domain orchestration logic in
  `cli/commands/`.

WHY THIS LAYER EXISTS:
  Previously, command modules (`dock.py`, `rescore.py`, `traj.py`) mixed SQLite
  transactions and Nextflow orchestration with hundreds of lines of `Table(...)` column
  definitions and markup formatting. Extracting presentation logic into `cli.views`
  keeps command handlers concise, testable, and focused strictly on data flow.
=========================================================================================
"""
