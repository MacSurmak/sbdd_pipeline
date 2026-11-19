"""
=========================================================================================
MODULE: core.chem.formats.mae
=========================================================================================
ARCHITECTURAL ROLE & RUNTIME ISOLATION:
  Provides pure-Python, zero-dependency parsers for Schrödinger Maestro `.mae` and
  compressed `.maegz` files.

WHY THIS MODULE IS ESSENTIAL:
  By architectural law, the system Conda orchestration runtime (`sbdd_cluster_env`) is
  strictly isolated from the proprietary Schrödinger Apptainer container. However,
  orchestration and open-source workers occasionally need to read:
    1. 3D atom coordinates (`r_m_x_coord`, `r_m_y_coord`, `r_m_z_coord`) from a
       reference `.mae`/`.maegz` ligand to compute pocket bounding boxes;
    2. Receptor-level header properties (such as `r_psp_Prime_Membrane_Thickness`
       injected by `APPLY_MEMBRANE`) from `f_m_ct` blocks for MM-PBSA setup.
  Parsing the structured Maestro block grammar directly in Python eliminates the need
  to spin up a licensed Schrödinger container merely to read coordinates or headers.
=========================================================================================
"""

import gzip
from pathlib import Path
import shlex


def _read_mae_lines(mae_path: Path) -> list[str]:
    resolved = mae_path.resolve()
    if not resolved.exists() or resolved.stat().st_size == 0:
        raise FileNotFoundError(
            f"FATAL: Maestro structure file missing or empty: {resolved}"
        )
    if resolved.suffix.lower() == ".maegz":
        with gzip.open(resolved, "rt", encoding="utf-8", errors="ignore") as gz_f:
            return gz_f.read().splitlines()
    return resolved.read_text(encoding="utf-8", errors="ignore").splitlines()


def _tokenize_mae_line(line: str) -> list[str]:
    """Tokenizes a Maestro .mae row treating only double quotes ('\"') as delimiters (allowing apostrophes like C1')."""
    lex = shlex.shlex(line, posix=True)
    lex.whitespace_split = True
    lex.quotes = '"'
    lex.commenters = ""
    return list(lex)


def parse_mae_atom_coords(mae_path: Path) -> list[tuple[float, float, float]]:
    """
    Extracts 3D Cartesian coordinates (x, y, z) from all `m_atom[N] { ... }` blocks
    in a `.mae` or `.maegz` file.
    """
    lines = _read_mae_lines(mae_path)

    coords: list[tuple[float, float, float]] = []
    in_atom_block = False
    in_data_rows = False
    headers: list[str] = []
    x_idx = -1
    y_idx = -1
    z_idx = -1

    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("m_atom[") and "{" in line:
            in_atom_block = True
            in_data_rows = False
            headers = []
            continue
        if in_atom_block:
            if line == ":::":
                if not in_data_rows:
                    in_data_rows = True
                    if (
                        "r_m_x_coord" not in headers
                        or "r_m_y_coord" not in headers
                        or "r_m_z_coord" not in headers
                    ):
                        raise ValueError(
                            f"FATAL: Coordinate columns missing in m_atom block of {mae_path}!"
                        )
                    x_idx = headers.index("r_m_x_coord") + 1
                    y_idx = headers.index("r_m_y_coord") + 1
                    z_idx = headers.index("r_m_z_coord") + 1
                else:
                    in_atom_block = False
                    in_data_rows = False
                continue
            if line == "}":
                in_atom_block = False
                in_data_rows = False
                continue
            if not in_data_rows:
                headers.append(line.split()[0])
            else:
                tokens = _tokenize_mae_line(line)
                if len(tokens) > max(x_idx, y_idx, z_idx):
                    coords.append(
                        (
                            float(tokens[x_idx]),
                            float(tokens[y_idx]),
                            float(tokens[z_idx]),
                        )
                    )
    return coords


def extract_mae_ct_float_property(
    mae_path: Path, property_key: str
) -> float | None:
    """
    Reads a float property (such as `r_psp_Prime_Membrane_Thickness`) from the `f_m_ct`
    connection-table header of a `.mae` or `.maegz` file without parsing atom records.
    Returns `None` if the file does not exist or the property is absent.
    """
    if not mae_path.exists() or mae_path.stat().st_size == 0:
        return None

    lines = _read_mae_lines(mae_path)
    in_ct = False
    in_vals = False
    keys: list[str] = []
    vals: list[str] = []

    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("f_m_ct") and "{" in line:
            in_ct = True
            continue
        if in_ct:
            if line == ":::":
                in_vals = True
                continue
            if not in_vals:
                keys.append(line.split()[0])
            else:
                if line.startswith(("}", "m_")):
                    break
                vals.append(line)
                if len(vals) >= len(keys):
                    break

    if property_key in keys:
        idx = keys.index(property_key)
        if idx < len(vals):
            raw_val = vals[idx].strip().strip('"')
            if not raw_val or raw_val == "<>":
                return None
            return float(raw_val)
    return None
