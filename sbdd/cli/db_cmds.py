"""CLI handlers for `sbdd db status|optimize|migrate`."""

from __future__ import annotations

import argparse
from pathlib import Path

from rich.console import Console
from rich.table import Table

from sbdd.db import (
    DEFAULT_MIGRATE_BATCH_SIZE,
    inspect_database_status,
    migrate_database,
    open_project_db,
    optimize_database,
    resolve_project_db_url,
)


def _format_bytes(size_bytes: int | None) -> str:
    if size_bytes is None:
        return "n/a"
    mib = size_bytes / (1024 * 1024)
    if mib >= 1.0:
        return f"{mib:.2f} MiB ({size_bytes:,} B)"
    kib = size_bytes / 1024
    return f"{kib:.1f} KiB ({size_bytes:,} B)"


def register_db_subcommands(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Registers the `sbdd db` subcommand group (`status`, `optimize`, `migrate`)."""
    p_db = subparsers.add_parser(
        "db",
        help="Inspect, optimize, or migrate the project 3NF database (SQLite WAL / PostgreSQL)",
    )
    db_sub = p_db.add_subparsers(dest="db_action", required=True)

    p_status = db_sub.add_parser("status", help="Show dialect, schema drift, size, and table row counts")
    p_status.add_argument(
        "--project-dir",
        type=Path,
        default=Path(),
        help="Project directory containing project.yaml / sbdd_state.db",
    )
    p_status.add_argument(
        "--db-url",
        type=str,
        default=None,
        help="Optional explicit SQLAlchemy database URL override",
    )

    p_opt = db_sub.add_parser("optimize", help="Run planner ANALYZE / WAL checkpoint / optional VACUUM")
    p_opt.add_argument(
        "--project-dir",
        type=Path,
        default=Path(),
        help="Project directory containing project.yaml / sbdd_state.db",
    )
    p_opt.add_argument(
        "--db-url",
        type=str,
        default=None,
        help="Optional explicit SQLAlchemy database URL override",
    )
    p_opt.add_argument(
        "--vacuum",
        action="store_true",
        help="Also run full VACUUM compaction (blocks writers while compacting)",
    )

    p_mig = db_sub.add_parser(
        "migrate",
        help="Atomically migrate all 3NF tables to another database URL (e.g. PostgreSQL 18)",
    )
    p_mig.add_argument(
        "--project-dir",
        type=Path,
        default=Path(),
        help="Source project directory",
    )
    p_mig.add_argument(
        "--from",
        dest="source_url",
        type=str,
        default=None,
        help="Optional explicit source database URL (defaults to project DB)",
    )
    p_mig.add_argument(
        "--to",
        dest="target_url",
        type=str,
        required=True,
        help="Target SQLAlchemy URL (e.g. postgresql+psycopg://user:pass@host:5432/sbdd)",
    )
    p_mig.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_MIGRATE_BATCH_SIZE,
        help="Batch size per bulk INSERT chunk (default: 1000)",
    )


def handle_db_command(args: argparse.Namespace, *, console: Console) -> int:
    """Dispatches `sbdd db status|optimize|migrate`."""
    if args.db_action == "status":
        engine, _ = open_project_db(
            args.project_dir,
            create_if_missing=False,
            db_url=args.db_url,
        )
        try:
            report = inspect_database_status(engine)
        finally:
            engine.dispose()

        console.print(f"[bold]Dialect:[/bold] {report.dialect}")
        console.print(f"[bold]URL:[/bold] {report.redacted_url}")
        console.print(f"[bold]Size:[/bold] {_format_bytes(report.size_bytes)}")
        if report.journal_mode is not None:
            console.print(
                f"[bold]SQLite PRAGMAs:[/bold] journal_mode={report.journal_mode}, "
                f"foreign_keys={report.foreign_keys_enabled}"
            )
        console.print(f"[bold]Migrations:[/bold] {report.applied_migrations} applied")
        drift_str = (
            "[green]OK (0 drift)[/green]"
            if not report.schema_drift
            else f"[red]{len(report.schema_drift)} issue(s): {', '.join(report.schema_drift[:5])}[/red]"
        )
        console.print(f"[bold]Schema Drift:[/bold] {drift_str}")

        tbl = Table(title=f"3NF Tables ({report.total_rows:,} total rows)")
        tbl.add_column("Table", style="cyan")
        tbl.add_column("Rows", justify="right", style="magenta")
        for row in report.table_counts:
            tbl.add_row(row.table_name, f"{row.row_count:,}")
        console.print(tbl)
        return 0 if not report.schema_drift else 1

    if args.db_action == "optimize":
        engine, _ = open_project_db(
            args.project_dir,
            create_if_missing=False,
            db_url=args.db_url,
        )
        try:
            res = optimize_database(engine, vacuum=bool(args.vacuum))
        finally:
            engine.dispose()
        console.print(
            f"[green]Optimized {res.dialect}[/green] ({res.redacted_url}): "
            f"{', '.join(res.operations)}"
        )
        console.print(
            f"[bold]Size:[/bold] {_format_bytes(res.size_before_bytes)} -> "
            f"{_format_bytes(res.size_after_bytes)}"
        )
        return 0

    if args.db_action == "migrate":
        source_url = resolve_project_db_url(
            args.project_dir,
            explicit_db_url=args.source_url,
        )
        mig = migrate_database(
            source_url,
            args.target_url,
            batch_size=args.batch_size,
        )
        console.print(
            f"[green]Migrated {mig.rows_copied:,} rows across {mig.tables_migrated} tables[/green]"
        )
        console.print(f"[bold]Source:[/bold] {mig.source_url}")
        console.print(f"[bold]Target:[/bold] {mig.target_url}")
        if mig.sequences_reset > 0:
            console.print(f"[bold]PostgreSQL Sequences Reset:[/bold] {mig.sequences_reset}")
        return 0

    raise RuntimeError(f"Unhandled db action: {args.db_action!r}")
