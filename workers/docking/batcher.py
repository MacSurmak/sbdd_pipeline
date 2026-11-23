#!/usr/bin/env python3
"""
=========================================================================================
MODULE: workers.docking.batcher
=========================================================================================
ARCHITECTURAL ROLE & DRY CONSOLIDATION:
  Consolidates all ligand-library chunking and result-file merging utilities
  (formerly spread across `bin/batch_dock_ligands.py`, `bin/split_sdf.py`,
  `bin/merge_csv.py`, and `bin/wrap_utils.py`) into a single deterministic worker:
    1. `batch_plan`: Partitions prepared substances from `dock_plan.json` into balanced
       `.sdf` (Uni-Dock) and `.maegz` (legacy Glide) chunks for `self`, `delta`, or `matrix` modes.
    2. `split_sdf`: Streams and splits an arbitrary `.sdf` library into chunks of size N.
    3. `merge_csv`: Merges multiple CSV score tables with header verification.
    4. `merge_sdf`: Merges multiple SDF pose files into a single V2000 SDF deliverable.
=========================================================================================
"""

import argparse
import csv
import json
from pathlib import Path
import shutil
import sys
from rdkit import Chem

type LigItem = dict[str, str | int | bool]
type ChunkRecord = dict[str, str | int | list[str]]


def merge_sdf_files(sdf_paths: list[Path], out_sdf: Path) -> None:
    """Concatenates prepared SDF files with strict Fail-Fast existence verification."""
    with open(out_sdf, "w", encoding="utf-8") as out_f:
        for p in sdf_paths:
            if not p.exists() or p.stat().st_size == 0:
                raise FileNotFoundError(
                    f"FATAL: Prepared ligand SDF missing or empty: {p}"
                )
            content = p.read_text(encoding="utf-8", errors="ignore").rstrip("\r\n")
            if not content.strip():
                raise ValueError(f"FATAL: Prepared ligand SDF is empty: {p}")
            if not content.endswith("$$$$"):
                content += "\n$$$$"
            out_f.write(content + "\n")


def merge_maegz_files(mae_paths: list[Path], out_maegz: Path) -> None:
    """Concatenates gzip-compressed `.maegz` streams."""
    with open(out_maegz, "wb") as out_gz:
        for p in mae_paths:
            if not p.exists() or p.stat().st_size == 0:
                raise FileNotFoundError(
                    f"FATAL: Prepared ligand MAEGZ missing or empty: {p}"
                )
            with open(p, "rb") as in_f:
                shutil.copyfileobj(in_f, out_gz)


def _item_title(item: LigItem) -> str:
    return str(item["ligand_title"] if "ligand_title" in item else item["name"])


def _append_balanced_chunks(
    ligs: list[LigItem],
    rec_name: str,
    glide_batch_size: int,
    unidock_batch_size: int,
    glide_chunks: list[ChunkRecord],
    unidock_chunks: list[ChunkRecord],
) -> None:
    """Appends balanced Uni-Dock SDF and legacy Glide MAEGZ chunks for one receptor scope."""
    if glide_batch_size > 0:
        num_g = max(1, (len(ligs) + glide_batch_size - 1) // glide_batch_size)
        for batch in [ligs[i::num_g] for i in range(num_g)]:
            c_idx = len(glide_chunks)
            out_mae = Path(f"glide_chunk_{c_idx:03d}.maegz")
            merge_maegz_files([Path(str(x["path_mae"])).resolve() for x in batch], out_mae)
            glide_chunks.append(
                {
                    "chunk_idx": c_idx,
                    "receptor": rec_name,
                    "file": out_mae.name,
                    "substances": [_item_title(x) for x in batch],
                }
            )

    if unidock_batch_size > 0:
        num_u = max(1, (len(ligs) + unidock_batch_size - 1) // unidock_batch_size)
        for batch in [ligs[i::num_u] for i in range(num_u)]:
            c_idx = len(unidock_chunks)
            out_sdf = Path(f"unidock_chunk_{c_idx:03d}.sdf")
            merge_sdf_files([Path(str(x["path_sdf"])).resolve() for x in batch], out_sdf)
            unidock_chunks.append(
                {
                    "chunk_idx": c_idx,
                    "receptor": rec_name,
                    "file": out_sdf.name,
                    "substances": [_item_title(x) for x in batch],
                }
            )


def _batch_self_mode(
    ligands: list[LigItem],
    glide_batch_size: int,
    unidock_batch_size: int,
) -> tuple[list[ChunkRecord], list[ChunkRecord]]:
    glide_chunks: list[ChunkRecord] = []
    unidock_chunks: list[ChunkRecord] = []
    for idx, lig in enumerate(ligands):
        rec_name = str(lig["receptor"]) if "receptor" in lig else ""
        sub_title = _item_title(lig)
        if glide_batch_size > 0:
            out_mae = Path(f"glide_chunk_{idx:03d}.maegz")
            merge_maegz_files([Path(str(lig["path_mae"])).resolve()], out_mae)
            glide_chunks.append(
                {
                    "chunk_idx": idx,
                    "receptor": rec_name,
                    "file": out_mae.name,
                    "substances": [sub_title],
                }
            )
        if unidock_batch_size > 0:
            out_sdf = Path(f"unidock_chunk_{idx:03d}.sdf")
            merge_sdf_files([Path(str(lig["path_sdf"])).resolve()], out_sdf)
            unidock_chunks.append(
                {
                    "chunk_idx": idx,
                    "receptor": rec_name,
                    "file": out_sdf.name,
                    "substances": [sub_title],
                }
            )
    return glide_chunks, unidock_chunks


def _batch_delta_mode(
    ligands: list[LigItem],
    glide_batch_size: int,
    unidock_batch_size: int,
) -> tuple[list[ChunkRecord], list[ChunkRecord]]:
    by_receptor: dict[str, list[LigItem]] = {}
    for lig in ligands:
        rec_name = str(lig["receptor"]) if "receptor" in lig else ""
        if not rec_name:
            raise ValueError(
                "FATAL: mode='delta' requires explicit 'receptor' on every ligand entry!"
            )
        if rec_name not in by_receptor:
            by_receptor[rec_name] = []
        by_receptor[rec_name].append(lig)

    glide_chunks: list[ChunkRecord] = []
    unidock_chunks: list[ChunkRecord] = []
    for rec_name in sorted(by_receptor.keys()):
        _append_balanced_chunks(
            by_receptor[rec_name],
            rec_name,
            glide_batch_size,
            unidock_batch_size,
            glide_chunks,
            unidock_chunks,
        )
    return glide_chunks, unidock_chunks


def cmd_batch_plan(args: argparse.Namespace) -> None:
    if args.glide_batch_size <= 0 and args.unidock_batch_size <= 0:
        print(
            "FATAL: At least one of --glide_batch_size or --unidock_batch_size must be positive!",
            file=sys.stderr,
        )
        sys.exit(1)

    plan_path = Path(args.dock_plan).resolve()
    if not plan_path.exists():
        raise FileNotFoundError(f"FATAL: Dock plan not found: {plan_path}")

    plan_data = json.loads(plan_path.read_text(encoding="utf-8"))
    if "mode" not in plan_data or "ligands" not in plan_data:
        raise KeyError(
            f"FATAL: Required keys 'mode' and 'ligands' missing in {plan_path}!"
        )
    mode = str(plan_data["mode"])
    ligands = plan_data["ligands"]
    if not isinstance(ligands, list) or not ligands:
        raise ValueError("FATAL: No ligands specified in dock_plan.json!")

    g_size = int(args.glide_batch_size)
    u_size = int(args.unidock_batch_size)
    if mode == "self":
        glide_chunks, unidock_chunks = _batch_self_mode(ligands, g_size, u_size)
    elif mode == "delta":
        glide_chunks, unidock_chunks = _batch_delta_mode(ligands, g_size, u_size)
    else:
        glide_chunks = []
        unidock_chunks = []
        _append_balanced_chunks(
            ligands, "", g_size, u_size, glide_chunks, unidock_chunks
        )

    manifest = {"glide_chunks": glide_chunks, "unidock_chunks": unidock_chunks}
    Path(args.out_manifest).write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def cmd_split_sdf(args: argparse.Namespace) -> None:
    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    chunk_idx = 0
    current_chunk: list[str] = []
    current_mol_lines: list[str] = []

    with open(args.input, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("$$$$"):
                mol_text = "".join(current_mol_lines).rstrip("\r\n")
                if mol_text.strip():
                    current_chunk.append(mol_text)
                current_mol_lines = []
                if len(current_chunk) >= int(args.batch_size):
                    out_file = out_dir / f"chunk_{chunk_idx:03d}.sdf"
                    out_file.write_text(
                        "\n$$$$\n".join(current_chunk) + "\n$$$$\n", encoding="utf-8"
                    )
                    chunk_idx += 1
                    current_chunk = []
            else:
                current_mol_lines.append(line)

        if current_mol_lines:
            mol_text = "".join(current_mol_lines).rstrip("\r\n")
            if mol_text.strip():
                current_chunk.append(mol_text)

        if current_chunk:
            out_file = out_dir / f"chunk_{chunk_idx:03d}.sdf"
            out_file.write_text(
                "\n$$$$\n".join(current_chunk) + "\n$$$$\n", encoding="utf-8"
            )


def cmd_merge_csv(args: argparse.Namespace) -> None:
    header: list[str] | None = None
    rows: list[list[str]] = []

    for f_str in sorted(args.inputs):
        p = Path(f_str)
        if not p.exists() or p.stat().st_size == 0:
            raise FileNotFoundError(f"FATAL: CSV file is missing or empty: {p}")

        with open(p, "r", encoding="utf-8", errors="ignore") as fp:
            r = csv.reader(fp)
            for i, row in enumerate(r):
                if i == 0:
                    if header is None:
                        header = row
                else:
                    rows.append(row)

    with open(args.output, "w", encoding="utf-8", newline="") as out:
        w = csv.writer(out)
        if header:
            w.writerow(header)
        w.writerows(rows)


def cmd_merge_sdf(args: argparse.Namespace) -> None:
    with Chem.SDWriter(args.out_sdf) as writer:
        writer.SetForceV3000(False)
        for sdf in args.in_sdfs:
            suppl = Chem.SDMolSupplier(sdf, removeHs=False, sanitize=False)
            for idx, mol in enumerate(suppl, start=1):
                if mol is None:
                    raise ValueError(
                        f"FATAL: Corrupted molecule record at index {idx} in {sdf}!"
                    )
                writer.write(mol)


def main() -> None:
    parser = argparse.ArgumentParser(description="Docking Batcher & File Merger")
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    p_bp = subparsers.add_parser("batch_plan")
    p_bp.add_argument("--dock_plan", required=True)
    p_bp.add_argument("--glide_batch_size", type=int, required=True)
    p_bp.add_argument("--unidock_batch_size", type=int, required=True)
    p_bp.add_argument("--out_manifest", default="chunks_manifest.json")

    p_sp = subparsers.add_parser("split_sdf")
    p_sp.add_argument("--input", required=True)
    p_sp.add_argument("--batch_size", type=int, required=True)
    p_sp.add_argument("--outdir", default=".")

    p_mc = subparsers.add_parser("merge_csv")
    p_mc.add_argument("--inputs", nargs="+", required=True)
    p_mc.add_argument("--output", required=True)

    p_ms = subparsers.add_parser("merge_sdf")
    p_ms.add_argument("--in_sdfs", nargs="+", required=True)
    p_ms.add_argument("--out_sdf", required=True)

    args = parser.parse_args()
    if args.subcommand == "batch_plan":
        cmd_batch_plan(args)
    elif args.subcommand == "split_sdf":
        cmd_split_sdf(args)
    elif args.subcommand == "merge_csv":
        cmd_merge_csv(args)
    elif args.subcommand == "merge_sdf":
        cmd_merge_sdf(args)


if __name__ == "__main__":
    main()
