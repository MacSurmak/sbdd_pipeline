"""
=========================================================================================
MODULE: sbdd.domain.chem.structure
=========================================================================================
ARCHITECTURAL ROLE & STRUCTURAL INVARIANTS:
  Pure domain layer for macromolecular PDB/mmCIF inspection, sanitization, multi-model
  splitting, chain-gap detection, heterogen instance enumeration, and FASTA construct
  clamping powered by Gemmi.
  Zero database, storage, or Slurm I/O.
=========================================================================================
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import re
from typing import Final
import gemmi

from sbdd.domain.chem.constants import STANDARD_PROTEIN_RESIDUES

_SUPPORTED_STRUCTURE_SUFFIXES: Final[frozenset[str]] = frozenset(
    {".pdb", ".cif", ".mmcif"}
)
MAX_CA_CA_DISTANCE_SQ_ANGSTROM: Final[float] = 20.25  # 4.5 A squared
_CIGAR_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"(\d+)([MID])")


def _read_gemmi_structure(struct_path: Path) -> gemmi.Structure:
    """Loads and validates a PDB or mmCIF structure file via Gemmi."""
    resolved = struct_path.expanduser().resolve()
    if not resolved.is_file() or resolved.stat().st_size == 0:
        raise FileNotFoundError(
            f"FATAL: Structure file not found or empty: {resolved}"
        )
    suffix = resolved.suffix.lower()
    if suffix not in _SUPPORTED_STRUCTURE_SUFFIXES:
        raise ValueError(
            f"FATAL: Unsupported structure format {suffix!r}. Expected .pdb or .cif/.mmcif"
        )
    st = gemmi.read_structure(str(resolved))
    if len(st) == 0:
        raise ValueError(f"FATAL: Structure contains zero models: {resolved}")
    return st


def _is_protein_residue(res: gemmi.Residue) -> bool:
    r_name = res.name.strip().upper()
    if r_name in STANDARD_PROTEIN_RESIDUES:
        return True
    tab = gemmi.find_tabulated_residue(r_name)
    return tab.is_amino_acid() and res.het_flag != "H"


def detect_chain_gaps(struct_path: Path) -> bool:
    """
    Detects internal missing loops / chain breaks across all models and chains
    in PDB or mmCIF files. Flags a gap if consecutive CA residues have either
    a sequence number jump > 1 or CA-CA Euclidean distance > 4.5 A.
    """
    st = _read_gemmi_structure(struct_path)
    for model in st:
        for chain in model:
            prev_ca: gemmi.Position | None = None
            prev_seq: int | None = None
            for res in chain:
                if not _is_protein_residue(res):
                    continue
                ca_atom = res.find_atom("CA", "*")
                if ca_atom is None:
                    continue
                raw_num = res.seqid.num
                if raw_num is None:
                    continue
                seq_num = int(raw_num)
                pos = ca_atom.pos
                if prev_ca is not None and prev_seq is not None:
                    dx = pos.x - prev_ca.x
                    dy = pos.y - prev_ca.y
                    dz = pos.z - prev_ca.z
                    dist_sq = dx * dx + dy * dy + dz * dz
                    if (seq_num - prev_seq > 1) or dist_sq > MAX_CA_CA_DISTANCE_SQ_ANGSTROM:
                        return True
                prev_ca = pos
                prev_seq = seq_num
    return False


def _filter_model_to_clean_structure(
    src_st: gemmi.Structure,
    model_idx: int,
    allowed_resnames: frozenset[str],
) -> gemmi.Structure:
    """Builds a single-model sanitized Structure keeping only protein + declared heterogens."""
    clean_st = gemmi.Structure()
    clean_st.name = src_st.name
    clean_st.cell = src_st.cell
    clean_st.spacegroup_hm = src_st.spacegroup_hm

    src_model = src_st[model_idx]
    dst_model = gemmi.Model(src_model.num)
    for src_chain in src_model:
        dst_chain = gemmi.Chain(src_chain.name)
        for res in src_chain:
            r_name = res.name.strip().upper()
            if _is_protein_residue(res) or r_name in allowed_resnames:
                dst_chain.add_residue(res.clone())
        if len(dst_chain) > 0:
            dst_model.add_chain(dst_chain)
    clean_st.add_model(dst_model)
    return clean_st


def sanitize_and_split_models(
    struct_path: Path,
    dest_dir: Path,
    base_name: str,
    *,
    allowed_ligand: str | None = None,
    allowed_cofactors: Sequence[str] = (),
    allowed_ions: Sequence[str] = (),
) -> list[tuple[str, Path]]:
    """
    Parses a PDB/mmCIF structure, performs Fail-Fast verification that all explicitly
    declared ligand, cofactors, and ions are present, strips undeclared heterogens and
    crystallization waters, and writes sanitized complex PDB frame(s) under `dest_dir`.
    """
    st = _read_gemmi_structure(struct_path)

    all_resnames: set[str] = set()
    for model in st:
        for chain in model:
            for res in chain:
                all_resnames.add(res.name.strip().upper())

    if allowed_ligand and allowed_ligand.strip().upper() not in all_resnames:
        raise ValueError(
            f"FATAL: Explicitly specified ligand '{allowed_ligand}' was not found in "
            f"{struct_path.name}! Available residues: {sorted(all_resnames)}"
        )
    for cof in allowed_cofactors:
        if cof.strip().upper() not in all_resnames:
            raise ValueError(
                f"FATAL: Explicitly specified cofactor '{cof}' was not found in "
                f"{struct_path.name}! Available residues: {sorted(all_resnames)}"
            )
    for ion in allowed_ions:
        if ion.strip().upper() not in all_resnames:
            raise ValueError(
                f"FATAL: Explicitly specified ion '{ion}' was not found in "
                f"{struct_path.name}! Available residues: {sorted(all_resnames)}"
            )

    allowed_set: set[str] = set()
    if allowed_ligand:
        allowed_set.add(allowed_ligand.strip().upper())
    for c in allowed_cofactors:
        allowed_set.add(c.strip().upper())
    for i in allowed_ions:
        allowed_set.add(i.strip().upper())
    allowed_frozen = frozenset(allowed_set)

    results: list[tuple[str, Path]] = []
    num_models = len(st)
    for idx in range(num_models):
        frame_name = f"{base_name}_m{idx + 1}" if num_models > 1 else base_name
        frame_dir = dest_dir / frame_name
        frame_dir.mkdir(parents=True, exist_ok=True)
        out_pdb = frame_dir / f"{frame_name}_raw.pdb"
        clean_st = _filter_model_to_clean_structure(st, idx, allowed_frozen)
        clean_st.write_pdb(str(out_pdb))
        results.append((frame_name, out_pdb))

    return results


def enumerate_heterogen_instances(
    pdb_path: Path, resname: str
) -> list[tuple[str, int]]:
    """
    Returns deterministic `(chain_id, resnum)` pairs for every physical instance of
    `resname` present in model 0 of `pdb_path`.
    """
    st = _read_gemmi_structure(pdb_path)
    clean_res = resname.strip().upper()
    instances: list[tuple[str, int]] = []
    for chain in st[0]:
        for res in chain:
            if res.name.strip().upper() == clean_res:
                if res.seqid.num is None:
                    raise ValueError(
                        f"FATAL: Residue '{clean_res}' in chain '{chain.name}' is missing sequence number!"
                    )
                instances.append((chain.name.strip(), int(res.seqid.num)))
    if not instances:
        raise ValueError(
            f"FATAL: Residue '{clean_res}' not found in sanitized frame {pdb_path}!"
        )
    return instances


def extract_resolved_sequences_by_chain(struct_path: Path) -> dict[str, str]:
    """Extracts 1-letter amino acid sequences from resolved CA protein chains in model 0."""
    st = _read_gemmi_structure(struct_path)
    chain_seqs: dict[str, str] = {}
    for chain in st[0]:
        letters: list[str] = []
        for res in chain:
            if not _is_protein_residue(res):
                continue
            if res.find_atom("CA", "*") is None:
                continue
            rname = res.name.strip().upper()
            code = gemmi.find_tabulated_residue(rname).one_letter_code.strip().upper()
            letters.append(code if len(code) == 1 and code.isalpha() else "X")
        if letters:
            chain_seqs[chain.name.strip()] = "".join(letters)
    return chain_seqs


def build_multi_fasta(chain_dict: dict[str, str]) -> str:
    """Encodes a chain-to-sequence dictionary into a canonical multi-FASTA string."""
    return "\n".join(f">{c}\n{s}" for c, s in sorted(chain_dict.items()))


def parse_fasta_records(fasta_path: Path) -> dict[str, str]:
    """Parses a FASTA file into `{record_id: UPPERCASE_SEQUENCE}`."""
    resolved = fasta_path.expanduser().resolve()
    if not resolved.is_file() or resolved.stat().st_size == 0:
        raise FileNotFoundError(f"FATAL: FASTA file not found or empty: {resolved}")

    records: dict[str, str] = {}
    curr_id: str | None = None
    curr_seq: list[str] = []
    for raw_line in resolved.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if curr_id is not None and curr_seq:
                records[curr_id] = "".join(curr_seq).replace(" ", "").upper()
            curr_id = line[1:].split()[0].strip()
            curr_seq = []
        else:
            curr_seq.append(line)
    if curr_id is not None and curr_seq:
        records[curr_id] = "".join(curr_seq).replace(" ", "").upper()

    if not records:
        raise ValueError(f"FATAL: FASTA file {resolved} contains no valid sequences.")
    return records


def align_and_clamp_sequence(struct_seq: str, full_fasta_seq: str) -> str:
    """
    Globally aligns a resolved construct sequence against a full-length gene FASTA
    sequence via Gemmi and clamps the FASTA strictly to the resolved construct span.
    """
    if not struct_seq.strip() or not full_fasta_seq.strip():
        raise ValueError("FATAL: Both struct_seq and full_fasta_seq must be non-empty.")

    alignment = gemmi.align_string_sequences(
        list(full_fasta_seq), list(struct_seq), []
    )
    if alignment.match_count == 0:
        raise ValueError(
            "FATAL: Provided FASTA sequence cannot be aligned to experimental structure!"
        )

    pos_fasta = 0
    first_match: int | None = None
    last_match: int = 0
    for len_str, op in _CIGAR_TOKEN_RE.findall(alignment.cigar_str()):
        length = int(len_str)
        if op == "M":
            if first_match is None:
                first_match = pos_fasta
            last_match = pos_fasta + length
            pos_fasta += length
        elif op == "I":
            pos_fasta += length

    if first_match is None or last_match <= first_match:
        raise ValueError(
            "FATAL: Provided FASTA sequence produced an empty aligned span!"
        )
    return full_fasta_seq[first_match:last_match]


def resolve_target_sequence(
    struct_path: Path,
    *,
    fasta_path: Path | None,
    has_gaps: bool,
) -> str | None:
    """
    Deterministically resolves a Target's reference multi-FASTA sequence:
    - Continuous structure without FASTA -> extracts directly from 3D CA coordinates.
    - Structure with gaps and no FASTA -> returns None (awaiting `sbdd add fasta` / heal).
    - Explicit FASTA provided -> aligns and clamps construct sequence per chain.
    """
    resolved_chains = extract_resolved_sequences_by_chain(struct_path)
    if not resolved_chains:
        raise ValueError(f"FATAL: No amino acid chains found in {struct_path.name}!")

    if fasta_path is None:
        return build_multi_fasta(resolved_chains) if not has_gaps else None

    fasta_records = parse_fasta_records(fasta_path)
    clamped_chains: dict[str, str] = {}
    if len(resolved_chains) == 1 and len(fasta_records) == 1:
        c_id = next(iter(resolved_chains.keys()))
        full_seq = next(iter(fasta_records.values()))
        clamped_chains[c_id] = align_and_clamp_sequence(resolved_chains[c_id], full_seq)
    else:
        for c_id, r_seq in resolved_chains.items():
            if c_id in fasta_records:
                clamped_chains[c_id] = align_and_clamp_sequence(
                    r_seq, fasta_records[c_id]
                )
            elif len(fasta_records) == 1:
                full_seq = next(iter(fasta_records.values()))
                clamped_chains[c_id] = align_and_clamp_sequence(r_seq, full_seq)
            else:
                raise KeyError(
                    f"FATAL: Chain '{c_id}' in structure has no matching header in "
                    f"multi-FASTA {fasta_path.name}! Available headers: {list(fasta_records.keys())}"
                )
    return build_multi_fasta(clamped_chains)
