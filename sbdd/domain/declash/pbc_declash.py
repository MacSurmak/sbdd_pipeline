#!/usr/bin/env python3
"""
=========================================================================================
MODULE: sbdd.domain.declash.pbc_declash
=========================================================================================
ARCHITECTURAL ROLE & PHYSICAL INVARIANT:
  Rigid-body molecular de-clasher for GROMACS membrane/solvent systems that prevents
  infinite Lennard-Jones forces and LINCS constraint failures at step 0 of energy
  minimization.

WHY WHOLE-MOLECULE DE-CLASHING IS REQUIRED:
  In AMBER Lipid21 topologies, a single phospholipid molecule spans multiple residues
  (headgroup + two acyl tails). Moving individual residues independently stretches
  covalent C-C bonds across residue boundaries and triggers immediate LINCS crashes.
  This module parses the `[ molecules ]` section of `topol.top` to translate entire
  covalently connected molecules as rigid bodies via sequential Gauss-Seidel overlap
  resolution while keeping the dry protein-ligand complex (`--dry-top`) fixed.
=========================================================================================
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
import importlib
import json
import math
import os
from pathlib import Path
import re
import socket
import time
from typing import Dict, Final, List, Tuple

import numpy as np

_MIN_GRO_LINES: Final[int] = 3
_MIN_MOLECULE_PARTS: Final[int] = 2
_MIN_DIST_SQ_TOL: Final[float] = 1e-16
_MIN_UNIT_DIST_TOL: Final[float] = 1e-6
_MIN_MOVE_NORM_TOL: Final[float] = 1e-12
_SCALE_EPS: Final[float] = 1e-8


def read_text_with_includes(path: Path, max_depth: int) -> str:
    """Recursively expands `#include` directives if the included file exists locally."""
    seen: set[Path] = set()

    def _read(p: Path, depth: int) -> str:
        if depth > max_depth:
            raise RuntimeError(f"Exceeded include depth {max_depth} while reading {p}")
        resolved = p.resolve()
        if resolved in seen:
            return ""
        seen.add(resolved)
        base = resolved.parent
        out_lines: List[str] = []
        for line in resolved.read_text(errors="ignore").splitlines():
            m = re.match(r'^\s*#include\s+["<]([^">]+)[">]\s*$', line)
            if not m:
                out_lines.append(line)
                continue
            inc = m.group(1)
            cand = base / inc
            if cand.exists():
                out_lines.append(_read(cand, depth + 1))
            else:
                out_lines.append(line)
        return "\n".join(out_lines)

    return _read(path, 0)


def read_gro(
    path: Path,
) -> Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reads a GROMACS `.gro` file into `(title, coords[n,3], resid[n], resname[n], atomname[n], box[3])`."""
    lines = path.read_text(errors="ignore").splitlines()
    if len(lines) < _MIN_GRO_LINES:
        raise ValueError(f"{path} does not look like a .gro file.")
    title = lines[0].rstrip("\n")
    nat = int(lines[1].strip())
    if len(lines) < 3 + nat:
        raise ValueError(f"{path}: declared {nat} atoms, but file is truncated.")
    coords = np.zeros((nat, 3), dtype=np.float64)
    resid = np.zeros(nat, dtype=np.int32)
    resname = np.empty(nat, dtype="U8")
    atomname = np.empty(nat, dtype="U8")

    for i in range(nat):
        l_str = lines[2 + i]
        resid[i] = int(l_str[0:5])
        resname[i] = l_str[5:10].strip()
        atomname[i] = l_str[10:15].strip()
        coords[i, 0] = float(l_str[20:28])
        coords[i, 1] = float(l_str[28:36])
        coords[i, 2] = float(l_str[36:44])

    box = np.array(list(map(float, lines[2 + nat].split()[:3])), dtype=np.float64)
    return title, coords, resid, resname, atomname, box


def write_gro(
    path: Path,
    title: str,
    coords: np.ndarray,
    resid: np.ndarray,
    resname: np.ndarray,
    atomname: np.ndarray,
    box: np.ndarray,
) -> None:
    """Writes a standard fixed-column GROMACS `.gro` coordinate file."""
    nat = coords.shape[0]
    with path.open("w", encoding="utf-8") as f:
        f.write(f"{title}\n")
        f.write(f"{nat:5d}\n")
        for i in range(nat):
            f.write(
                f"{resid[i]:5d}{str(resname[i])[:5]:<5}{str(atomname[i])[:5]:>5}{(i + 1) % 100000:5d}"
                f"{coords[i, 0]:8.3f}{coords[i, 1]:8.3f}{coords[i, 2]:8.3f}\n"
            )
        f.write(f"{box[0]:10.5f}{box[1]:10.5f}{box[2]:10.5f}\n")


def parse_moleculetype_atomcounts(top_text: str) -> Dict[str, int]:
    """Parses `[ moleculetype ]` atom counts from expanded topology text."""
    lines = top_text.splitlines()
    mt_idx = [
        i
        for i, l_str in enumerate(lines)
        if re.match(r"^\s*\[\s*moleculetype\s*\]\s*$", l_str, re.I)
    ]
    out: Dict[str, int] = {}
    for idx in mt_idx:
        j = idx + 1
        while j < len(lines) and (
            lines[j].strip() == "" or lines[j].lstrip().startswith(";")
        ):
            j += 1
        if j >= len(lines):
            continue
        name = lines[j].split()[0]

        k = j + 1
        atoms_start = None
        while k < len(lines):
            if re.match(r"^\s*\[\s*moleculetype\s*\]\s*$", lines[k], re.I):
                break
            if re.match(r"^\s*\[\s*system\s*\]\s*$", lines[k], re.I):
                break
            if re.match(r"^\s*\[\s*atoms\s*\]\s*$", lines[k], re.I):
                atoms_start = k + 1
                break
            k += 1
        if atoms_start is None:
            continue

        n = 0
        k = atoms_start
        while k < len(lines):
            if re.match(r"^\s*\[", lines[k]):
                break
            s = lines[k].strip()
            if s and (not s.startswith(";")) and (not s.startswith("#")):
                n += 1
            k += 1
        out[name] = n
    return out


def parse_molecules(top_text: str) -> List[Tuple[str, int]]:
    """Parses the ordered `(moleculetype, count)` list from `[ molecules ]`."""
    lines = top_text.splitlines()
    idx = None
    for i, l_str in enumerate(lines):
        if re.match(r"^\s*\[\s*molecules\s*\]\s*$", l_str, re.I):
            idx = i
            break
    if idx is None:
        raise ValueError("Topology does not contain a [ molecules ] section.")
    out: List[Tuple[str, int]] = []
    i = idx + 1
    while i < len(lines):
        l_str = lines[i]
        if re.match(r"^\s*\[", l_str):
            break
        s = l_str.strip()
        if s and (not s.startswith(";")) and (not s.startswith("#")):
            parts = s.split()
            if len(parts) >= _MIN_MOLECULE_PARTS:
                out.append((parts[0], int(float(parts[1]))))
        i += 1
    if not out:
        raise ValueError("[ molecules ] section is empty.")
    return out


@dataclass(frozen=True)
class MolRange:
    moltype: str
    start: int
    end: int


def build_molecule_ranges(
    natoms: int, atomcounts: Dict[str, int], mol_list: List[Tuple[str, int]]
) -> List[MolRange]:
    """Maps every molecule instance in the system to its contiguous `[start, end)` atom slice."""
    ranges: List[MolRange] = []
    idx = 0
    for mt, count in mol_list:
        if mt not in atomcounts:
            raise ValueError(f"Cannot find [ moleculetype ] {mt} in topology.")
        n = atomcounts[mt]
        for _ in range(count):
            ranges.append(MolRange(mt, idx, idx + n))
            idx += n
    if idx != natoms:
        raise ValueError(f"Topology expands to {idx} atoms, but .gro has {natoms}.")
    return ranges


def wrap(coords: np.ndarray, box: np.ndarray) -> np.ndarray:
    return coords - np.floor(coords / box) * box


def wrap_molecules(
    coords: np.ndarray, box: np.ndarray, mol_slices: List[slice]
) -> np.ndarray:
    """Wraps whole molecules into `[0, box)` by their center of geometry."""
    out = coords.astype(np.float64, copy=True)
    for sl in mol_slices:
        com = out[sl].mean(axis=0)
        shift = -np.floor(com / box) * box
        if np.any(shift):
            out[sl] += shift
    return out


def min_image(d: np.ndarray, box: np.ndarray) -> np.ndarray:
    return d - box * np.round(d / box)


def is_heavy(atomname: str) -> bool:
    a = atomname.strip().upper()
    if a == "EPW":
        return False
    return not (a.startswith("H") or a.startswith("D"))


def find_clashes(
    coords: np.ndarray,
    box: np.ndarray,
    atom_molid: np.ndarray,
    atomname: np.ndarray,
    cutoff: float,
    max_pairs: int,
    heavy_only: bool,
) -> List[Tuple[int, int, np.ndarray, float]]:
    """Cell-list spatial hash search for inter-molecular atomic overlaps `< cutoff` nm."""
    L = box.astype(np.float64)
    coords = coords.astype(np.float64)

    if heavy_only:
        mask = np.array([is_heavy(a) for a in atomname], dtype=bool)
    else:
        mask = np.array([a.strip().upper() != "EPW" for a in atomname], dtype=bool)

    idxs = np.nonzero(mask)[0]
    pos = wrap(coords[idxs], L)
    mol = atom_molid[idxs]

    nx = max(int(L[0] / cutoff), 1)
    ny = max(int(L[1] / cutoff), 1)
    nz = max(int(L[2] / cutoff), 1)
    sx, sy, sz = L[0] / nx, L[1] / ny, L[2] / nz

    cx = (pos[:, 0] / sx).astype(np.int32) % nx
    cy = (pos[:, 1] / sy).astype(np.int32) % ny
    cz = (pos[:, 2] / sz).astype(np.int32) % nz
    cell_id = (cx * ny + cy) * nz + cz

    order = np.argsort(cell_id)
    cell_id = cell_id[order]
    pos = pos[order]
    mol = mol[order]
    idxs = idxs[order]

    unique, start = np.unique(cell_id, return_index=True)
    end = np.r_[start[1:], len(cell_id)]
    slices = {int(u): (int(s), int(e)) for u, s, e in zip(unique, start, end)}
    neigh = [
        (dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
    ]
    c2 = cutoff * cutoff

    out: List[Tuple[int, int, np.ndarray, float]] = []
    for u_val, st_val, en_val in zip(unique, start, end):
        u = int(u_val)
        st = int(st_val)
        en = int(en_val)
        cz_u = u % nz
        tmp = u // nz
        cy_u = tmp % ny
        cx_u = tmp // ny
        for dx, dy, dz in neigh:
            u_n = (((cx_u + dx) % nx) * ny + ((cy_u + dy) % ny)) * nz + (
                (cz_u + dz) % nz
            )
            if u_n not in slices:
                continue
            st2, en2 = slices[u_n]
            if u_n < u:
                continue
            for ii in range(st, en):
                jj0 = st2 if u_n != u else ii + 1
                mi = int(mol[ii])
                for jj in range(jj0, en2):
                    mj = int(mol[jj])
                    if mi == mj:
                        continue
                    d = min_image(pos[jj] - pos[ii], L)
                    r2 = float(d.dot(d))
                    if r2 < c2:
                        r = math.sqrt(r2) if r2 > _MIN_DIST_SQ_TOL else 0.0
                        uvec = (
                            d / r
                            if r > _MIN_UNIT_DIST_TOL
                            else np.array([1.0, 0.0, 0.0], dtype=np.float64)
                        )
                        out.append((int(idxs[ii]), int(idxs[jj]), uvec, float(r)))
                        if len(out) >= max_pairs:
                            return out
    return out


def _resolve_declash_telemetry_context() -> tuple[str, int, str, str]:
    master_ip = (
        os.environ["MASTER_IP"].strip()
        if ("MASTER_IP" in os.environ and os.environ["MASTER_IP"].strip())
        else ""
    )
    udp_port = (
        int(os.environ["UDP_PORT"].strip())
        if ("UDP_PORT" in os.environ and os.environ["UDP_PORT"].strip().isdigit())
        else 0
    )
    if "SLURM_NODENAME" in os.environ and os.environ["SLURM_NODENAME"].strip():
        node_name = os.environ["SLURM_NODENAME"].strip()
    elif "SLURMD_NODENAME" in os.environ and os.environ["SLURMD_NODENAME"].strip():
        node_name = os.environ["SLURMD_NODENAME"].strip()
    else:
        node_name = socket.gethostname().split(".")[0]

    if "SBDD_TASK_ID" in os.environ and os.environ["SBDD_TASK_ID"].strip():
        task_id = os.environ["SBDD_TASK_ID"].strip()
    elif "SLURM_JOB_NAME" in os.environ and os.environ["SLURM_JOB_NAME"].strip():
        j_id = (
            os.environ["SLURM_JOB_ID"].strip()
            if "SLURM_JOB_ID" in os.environ
            else "0"
        )
        task_id = f"{os.environ['SLURM_JOB_NAME'].strip()} (#{j_id})"
    else:
        task_id = f"declash_{os.getpid()}"
    return master_ip, udp_port, node_name, task_id


def _emit_declash_udp(
    udp_sock: socket.socket,
    master_ip: str,
    udp_port: int,
    node_name: str,
    task_id: str,
    t_start: float,
    niter: int,
    step_i: int,
    n_clashes: int,
    event: str,
) -> None:
    if not (master_ip and udp_port > 0):
        return
    elapsed = max(0.001, time.monotonic() - t_start)
    rate = step_i / elapsed if step_i > 0 else 0.0
    payload = {
        "tool": "declash",
        "task": task_id,
        "session_id": f"declash_{task_id}",
        "stage": f"clashes:{n_clashes}",
        "node": node_name,
        "event": event,
        "step": step_i,
        "total": niter,
        "dt_ps": None,
        "unit": "it",
        "hardware": {"cpu": {"allocated_cores": 1}},
        "performance": {"elapsed_s": round(elapsed, 1)},
        "display_step": step_i,
        "display_total": niter,
        "step_info": f"[cyan]{step_i}/{niter} it[/cyan] [dim](clashes: {n_clashes})[/dim]",
        "speed": f"{rate:>5.1f} it/s" if rate > 0 else "-- it/s",
        "eta": (
            f"{int((niter - step_i) / rate)}s"
            if rate > 0 and step_i < niter
            else "done"
        ),
    }
    udp_sock.sendto(json.dumps(payload).encode("utf-8"), (master_ip, udp_port))


def _cap_displacement(
    mid: int,
    d: np.ndarray,
    moved: np.ndarray,
    mobile_mol: np.ndarray,
    max_move: float,
) -> np.ndarray:
    if not mobile_mol[mid]:
        return np.zeros(3, dtype=np.float64)
    trial = moved[mid] + d
    if np.linalg.norm(trial) <= max_move:
        return d
    rem = max_move - float(np.linalg.norm(moved[mid]))
    if rem <= 0:
        return np.zeros(3, dtype=np.float64)
    dn = float(np.linalg.norm(d))
    if dn < _MIN_MOVE_NORM_TOL:
        return np.zeros(3, dtype=np.float64)
    return d * (rem / dn)


def _apply_clash_iteration(
    coords: np.ndarray,
    clashes: List[Tuple[int, int, np.ndarray, float]],
    mol_slices: List[slice],
    atom_molid: np.ndarray,
    mobile_mol: np.ndarray,
    restrict_xy_mol: np.ndarray,
    cutoff: float,
    damping: float,
    max_move: float,
    tolerance: float,
    rng: np.random.Generator,
) -> int:
    moved = np.zeros((len(mol_slices), 3), dtype=np.float64)
    applied = 0
    for ai, aj, uvec, r in clashes:
        mi = int(atom_molid[ai])
        mj = int(atom_molid[aj])
        if (not mobile_mol[mi]) and (not mobile_mol[mj]):
            continue
        if r < tolerance:
            uvec = rng.normal(size=3)
            uvec /= np.linalg.norm(uvec) + _MIN_MOVE_NORM_TOL

        push = (cutoff - r) * damping
        if push <= 0:
            continue

        if mobile_mol[mi] and mobile_mol[mj]:
            di = -0.5 * push * uvec
            dj = +0.5 * push * uvec
        elif mobile_mol[mi]:
            di = -push * uvec
            dj = np.zeros(3, dtype=np.float64)
        else:
            di = np.zeros(3, dtype=np.float64)
            dj = +push * uvec

        di = _cap_displacement(mi, di, moved, mobile_mol, max_move)
        dj = _cap_displacement(mj, dj, moved, mobile_mol, max_move)
        if restrict_xy_mol[mi]:
            di[2] = 0.0
        if restrict_xy_mol[mj]:
            dj[2] = 0.0

        if np.any(di):
            coords[mol_slices[mi]] += di
            moved[mi] += di
            applied += 1
        if np.any(dj):
            coords[mol_slices[mj]] += dj
            moved[mj] += dj
            applied += 1
    return applied


def declash_sequential(
    coords: np.ndarray,
    box: np.ndarray,
    mol_ranges: List[MolRange],
    atom_molid: np.ndarray,
    atomname: np.ndarray,
    mobile_mol: np.ndarray,
    restrict_xy_mol: np.ndarray,
    cutoff: float,
    niter: int,
    damping: float,
    max_move: float,
    jitter_val: float,
    tolerance: float,
    max_pairs: int,
    heavy_only: bool,
    seed: int,
    verbose: bool,
    *,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Pure iterative Gauss-Seidel rigid-body molecular overlap resolver."""
    rng = np.random.default_rng(seed if seed >= 0 else None)
    L = box.astype(np.float64)
    nmol = len(mol_ranges)
    mol_slices = [slice(m.start, m.end) for m in mol_ranges]
    coords = wrap_molecules(coords.astype(np.float64), L, mol_slices)

    for it in range(niter):
        clashes = find_clashes(
            coords,
            L,
            atom_molid,
            atomname,
            cutoff,
            max_pairs=max_pairs,
            heavy_only=heavy_only,
        )
        if progress_callback is not None:
            progress_callback(it + 1, len(clashes), "update")
        if not clashes:
            if progress_callback is not None:
                progress_callback(niter, 0, "exit")
            if verbose:
                print(f"iter {it:3d}: clashes=0")
            return coords, {
                "cutoff_nm": float(cutoff),
                "iterations": float(it),
                "final_clashes": 0.0,
            }

        clashes.sort(key=lambda x: x[3])
        worst_r = clashes[0][3]
        applied = _apply_clash_iteration(
            coords,
            clashes,
            mol_slices,
            atom_molid,
            mobile_mol,
            restrict_xy_mol,
            cutoff,
            damping,
            max_move,
            tolerance,
            rng,
        )
        coords = wrap_molecules(coords, L, mol_slices)

        if verbose:
            print(
                f"iter {it:3d}: clashes={len(clashes):6d} applied={applied:6d} worst={worst_r:8.4f} nm"
            )

        if applied == 0:
            jitter = rng.normal(size=(nmol, 3)) * jitter_val
            jitter[~mobile_mol] = 0.0
            jitter[restrict_xy_mol, 2] = 0.0
            for mid in range(nmol):
                if mobile_mol[mid]:
                    coords[mol_slices[mid]] += jitter[mid]
            coords = wrap_molecules(coords, L, mol_slices)

    final = find_clashes(
        coords, L, atom_molid, atomname, cutoff, max_pairs=500000, heavy_only=heavy_only
    )
    if progress_callback is not None:
        progress_callback(niter, len(final), "exit")
    return coords, {
        "cutoff_nm": float(cutoff),
        "iterations": float(niter),
        "final_clashes": float(len(final)),
    }

def _count_dry_topology_atoms(dry_top: Path) -> int:
    if not dry_top.exists() or dry_top.stat().st_size == 0:
        raise FileNotFoundError(
            f"FATAL: Dry topology file missing or empty: {dry_top}"
        )
    pmd_mod = importlib.import_module("parmed")
    n_dry_atoms = len(pmd_mod.load_file(str(dry_top)).atoms)
    if n_dry_atoms <= 0:
        raise ValueError(f"FATAL: Dry topology {dry_top} resolved to 0 atoms!")
    return int(n_dry_atoms)


def _build_declash_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("-f", "--gro", required=True, type=Path)
    ap.add_argument("-p", "--top", required=True, type=Path)
    ap.add_argument("-o", "--out", required=True, type=Path)
    ap.add_argument("--cutoff", type=float, required=True)
    ap.add_argument("--niter", type=int, required=True)
    ap.add_argument("--damping", type=float, required=True)
    ap.add_argument("--max-move", type=float, required=True)
    ap.add_argument("--jitter", type=float, required=True)
    ap.add_argument("--tolerance", type=float, required=True)
    ap.add_argument("--max-pairs", type=int, default=5000)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--no-heavy-only", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--fix-moltype", action="append", default=[])
    ap.add_argument("--fix-first-n", type=int, default=0)
    ap.add_argument("--dry-top", type=Path, default=None)
    ap.add_argument("--restrict-xy-moltype", action="append", default=[])
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("-v", "--verbose", action="store_true")
    return ap


def main() -> None:
    args = _build_declash_parser().parse_args()

    title, coords, resid, resname, atomname, box = read_gro(args.gro)

    top_text = read_text_with_includes(args.top, 20)
    atomcounts = parse_moleculetype_atomcounts(top_text)
    mol_list = parse_molecules(top_text)
    mol_ranges = build_molecule_ranges(coords.shape[0], atomcounts, mol_list)
    mol_slices = [slice(m.start, m.end) for m in mol_ranges]

    bbox_center = 0.5 * (coords.min(axis=0) + coords.max(axis=0))
    coords = coords + (0.5 * box - bbox_center)

    if args.scale and abs(args.scale - 1.0) > _SCALE_EPS:
        sc = float(args.scale)
        center = box / 2.0
        coords = wrap_molecules(coords, box, mol_slices)
        coords = (coords - center) * sc + center
        box = box * sc
        coords = wrap_molecules(coords, box, mol_slices)

    atom_molid = np.empty(coords.shape[0], dtype=np.int32)
    moltype_names: List[str] = []
    for mid, m in enumerate(mol_ranges):
        atom_molid[m.start : m.end] = mid
        moltype_names.append(m.moltype)
    moltype_of_molid = np.array(moltype_names, dtype="U32")

    mobile = np.ones(len(mol_ranges), dtype=bool)
    if args.dry_top is not None:
        n_dry_atoms = _count_dry_topology_atoms(args.dry_top)
        for mid, m in enumerate(mol_ranges):
            if m.end <= n_dry_atoms:
                mobile[mid] = False
    if args.fix_first_n > 0:
        mobile[: args.fix_first_n] = False
    for mt in args.fix_moltype:
        mobile[moltype_of_molid == mt] = False

    restrict_xy = np.zeros(len(mol_ranges), dtype=bool)
    for mt in args.restrict_xy_moltype:
        restrict_xy[moltype_of_molid == mt] = True

    heavy_only = not args.no_heavy_only

    master_ip, udp_port, node_name, task_id = _resolve_declash_telemetry_context()
    t_start = time.monotonic()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp_sock:
        cb: Callable[[int, int, str], None] | None = (
            (
                lambda step_i, n_clashes, event: _emit_declash_udp(
                    udp_sock,
                    master_ip,
                    udp_port,
                    node_name,
                    task_id,
                    t_start,
                    args.niter,
                    step_i,
                    n_clashes,
                    event,
                )
            )
            if (master_ip and udp_port > 0)
            else None
        )
        new_coords, stats = declash_sequential(
            coords,
            box,
            mol_ranges,
            atom_molid,
            atomname,
            mobile,
            restrict_xy,
            args.cutoff,
            args.niter,
            args.damping,
            args.max_move,
            args.jitter,
            args.tolerance,
            args.max_pairs,
            heavy_only,
            args.seed,
            args.verbose,
            progress_callback=cb,
        )

    write_gro(
        args.out, title + " (declashed)", new_coords, resid, resname, atomname, box
    )

    if args.report is not None:
        pairs_raw = find_clashes(
            new_coords,
            box,
            atom_molid,
            atomname,
            args.cutoff,
            max_pairs=500000,
            heavy_only=True,
        )
        pairs = [(ai, aj, r) for ai, aj, _, r in pairs_raw]
        pairs.sort(key=lambda x: x[2])
        with args.report.open("w", encoding="utf-8") as f:
            f.write(f"declash stats: {stats}\n")
            f.write(f"worst inter-molecular heavy-atom contacts < {args.cutoff} nm:\n")
            for ai, aj, r in pairs[:50]:
                f.write(f"{r:10.5f} nm  atom {ai + 1:8d}  atom {aj + 1:8d}\n")


if __name__ == "__main__":
    main()
