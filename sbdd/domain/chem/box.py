"""
=========================================================================================
MODULE: sbdd.domain.chem.box
=========================================================================================
ARCHITECTURAL ROLE & POCKET GEOMETRY SSOT:
  Provides the Single Source of Truth for binding-pocket bounding-box calculation
  (`compute_autobox_geometry`), box dimension parsing (`parse_box_dims`), and PyMOL
  CGO wireframe rendering (`cgo_box_lines`).

WHY THIS MODULE EXISTS:
  Stochastic docking algorithms (Glide, Uni-Dock, GNINA) require strictly bounded
  search spaces anchored to the native/reference ligand barycenter. Any discrepancy
  between the box center passed to Uni-Dock, GNINA, or PyMOL visualization scripts
  leads to misaligned grids and unphysical binding modes. Centralizing box geometry
  here guarantees 100% coordinate identity across all docking engines and visualizers.
=========================================================================================
"""

from pathlib import Path
from typing import Tuple
from typing import Final
from sbdd.domain.chem.identity import load_rdkit_mol
from sbdd.domain.chem.mae import parse_mae_atom_coords

BOX_AXIS_COUNT: Final[int] = 3


def compute_autobox_geometry(
    ref_path: str | Path, autobox_add: float
) -> dict[str, tuple[float, ...]]:
    """
    Reads reference ligand 3D coordinates (`.sdf`, `.mol`, `.pdb`, `.mae`, `.maegz`)
    and computes:
      - `centroid`: arithmetic mean `(cx, cy, cz)` for Glide `GRID_CENTER`
      - `autobox_center`: bounding-box center `(bc_x, bc_y, bc_z)` for Uni-Dock / GNINA
      - `autobox_size`: padded box dimensions `(sx, sy, sz) = span + 2 * autobox_add`
      - `autobox_bounds`: `(min_x, max_x, min_y, max_y, min_z, max_z)` for PyMOL CGO
    """
    p = Path(ref_path).resolve()
    if not p.exists() or p.stat().st_size == 0:
        raise FileNotFoundError(f"FATAL: Reference ligand file missing or empty: {p}")

    pad = float(autobox_add)
    if pad < 0.0:
        raise ValueError(f"FATAL: autobox_add must be non-negative, got: {pad}")

    coords: list[tuple[float, float, float]] = []
    suffix = p.suffix.lower()
    if suffix in (".sdf", ".mol", ".pdb"):
        mol, _ = load_rdkit_mol(p)
        if mol.GetNumConformers() == 0:
            raise ValueError(f"FATAL: Reference ligand in {p} has no 3D conformer!")
        conf = mol.GetConformer()
        for i in range(mol.GetNumAtoms()):
            pos = conf.GetAtomPosition(i)
            coords.append((float(pos.x), float(pos.y), float(pos.z)))
    elif suffix in (".mae", ".maegz"):
        coords = parse_mae_atom_coords(p)
    else:
        raise ValueError(
            f"FATAL: Unsupported reference ligand format '{suffix}' for {p}"
        )

    if not coords:
        raise ValueError(f"FATAL: Zero atom coordinates extracted from {p}")

    xs = [c[0] for c in coords]
    ys = [c[1] for c in coords]
    zs = [c[2] for c in coords]

    cx = sum(xs) / len(xs)
    cy = sum(ys) / len(ys)
    cz = sum(zs) / len(zs)

    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    min_z, max_z = min(zs), max(zs)

    bc_x = 0.5 * (min_x + max_x)
    bc_y = 0.5 * (min_y + max_y)
    bc_z = 0.5 * (min_z + max_z)

    sx = (max_x - min_x) + 2.0 * pad
    sy = (max_y - min_y) + 2.0 * pad
    sz = (max_z - min_z) + 2.0 * pad

    return {
        "centroid": (cx, cy, cz),
        "autobox_center": (bc_x, bc_y, bc_z),
        "autobox_size": (sx, sy, sz),
        "autobox_bounds": (
            min_x - pad,
            max_x + pad,
            min_y - pad,
            max_y + pad,
            min_z - pad,
            max_z + pad,
        ),
    }


def parse_box_dims(val: str) -> Tuple[float, float, float]:
    """Parses a 3-element comma- or space-separated box dimension string into (w, h, d)."""
    parts = [float(x.strip()) for x in val.replace(",", " ").split() if x.strip()]
    if len(parts) == BOX_AXIS_COUNT:
        return (parts[0], parts[1], parts[2])
    raise ValueError(f"FATAL: Invalid box dimensions string: {val}")


def cgo_box_lines(
    min_x: float,
    max_x: float,
    min_y: float,
    max_y: float,
    min_z: float,
    max_z: float,
    r: float,
    g: float,
    b: float,
) -> str:
    """Generates a deterministic Python CGO wireframe box representation for PyMOL."""
    return f"""[
    BEGIN, LINES,
    COLOR, {r:.2f}, {g:.2f}, {b:.2f},
    VERTEX, {min_x:.3f}, {min_y:.3f}, {min_z:.3f},  VERTEX, {max_x:.3f}, {min_y:.3f}, {min_z:.3f},
    VERTEX, {max_x:.3f}, {min_y:.3f}, {min_z:.3f},  VERTEX, {max_x:.3f}, {max_y:.3f}, {min_z:.3f},
    VERTEX, {max_x:.3f}, {max_y:.3f}, {min_z:.3f},  VERTEX, {min_x:.3f}, {max_y:.3f}, {min_z:.3f},
    VERTEX, {min_x:.3f}, {max_y:.3f}, {min_z:.3f},  VERTEX, {min_x:.3f}, {min_y:.3f}, {min_z:.3f},
    VERTEX, {min_x:.3f}, {min_y:.3f}, {max_z:.3f},  VERTEX, {max_x:.3f}, {min_y:.3f}, {max_z:.3f},
    VERTEX, {max_x:.3f}, {min_y:.3f}, {max_z:.3f},  VERTEX, {max_x:.3f}, {max_y:.3f}, {max_z:.3f},
    VERTEX, {max_x:.3f}, {max_y:.3f}, {max_z:.3f},  VERTEX, {min_x:.3f}, {max_y:.3f}, {max_z:.3f},
    VERTEX, {min_x:.3f}, {max_y:.3f}, {max_z:.3f},  VERTEX, {min_x:.3f}, {min_y:.3f}, {max_z:.3f},
    VERTEX, {min_x:.3f}, {min_y:.3f}, {min_z:.3f},  VERTEX, {min_x:.3f}, {min_y:.3f}, {max_z:.3f},
    VERTEX, {max_x:.3f}, {min_y:.3f}, {min_z:.3f},  VERTEX, {max_x:.3f}, {min_y:.3f}, {max_z:.3f},
    VERTEX, {max_x:.3f}, {max_y:.3f}, {min_z:.3f},  VERTEX, {max_x:.3f}, {max_y:.3f}, {max_z:.3f},
    VERTEX, {min_x:.3f}, {max_y:.3f}, {min_z:.3f},  VERTEX, {min_x:.3f}, {max_y:.3f}, {max_z:.3f},
    END
]"""
