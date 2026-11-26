"""
=========================================================================================
MODULE: core.chem.gaps
=========================================================================================
ARCHITECTURAL ROLE:
  Canonical, single-source-of-truth gap detection, exact 1-to-1 PDB-to-FASTA mapping,
  and domain/window inpainting planner shared by `cli.commands.heal` (TUI preview) and
  `workers.heal.loop_inpaint` (ColabFold execution).
=========================================================================================
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Final

from Bio import Align
from Bio.Data.PDBData import protein_letters_3to1
from Bio.PDB import Chain, Structure
from Bio.PDB.Atom import Atom
from Bio.PDB.MMCIFParser import MMCIFParser
from Bio.PDB.PDBParser import PDBParser
from Bio.PDB.Polypeptide import is_aa
from Bio.PDB.Residue import Residue

MAX_FULL_AF2_LEN: Final[int] = 800
WINDOW_FLANK_AA: Final[int] = 100
MAX_WINDOW_LEN: Final[int] = 600
LARGE_IDR_GAP_THRESHOLD: Final[int] = 40
SHORT_LOOP_PRESET_THRESHOLD: Final[int] = 35


@dataclass(frozen=True)
class GapSpec:
    """Single internal missing-loop gap mapped onto both clamped AF2 and reference FASTA."""

    gap_idx: int
    af2_start: int
    af2_end: int
    orig_start: int
    orig_end: int
    cryst_left: int
    cryst_right: int
    length: int
    sequence: str


@dataclass(frozen=True)
class InpaintWindow:
    """Contiguous clamped-sequence segment/window assigned to one ColabFold invocation."""

    win_idx: int
    start: int
    end: int
    gaps: tuple[GapSpec, ...]


@dataclass(frozen=True)
class StructureGapReport:
    """Complete deterministic mapping of a crystal structure onto its reference FASTA."""

    chain_id: str
    clamped_seq: str
    first_resolved: int
    last_resolved: int
    internal_gaps: tuple[GapSpec, ...]
    superposition_pairs: tuple[dict[str, int | str], ...]


def is_protein_residue(res: Residue) -> bool:
    """Returns True for standard amino acids and selenomethionine/selenocysteine residues."""
    rname = res.get_resname().strip().upper()
    if is_aa(res) and res.get_id()[0] == " ":
        return True
    return rname in ("MSE", "CSE") and "CA" in res


def load_structure_checked(path: Path, label: str) -> Structure.Structure:
    """Loads a PDB or mmCIF structure and narrows its type from Optional."""
    path_lower = str(path).lower()
    parser = (
        MMCIFParser(QUIET=True)
        if path_lower.endswith((".cif", ".mmcif"))
        else PDBParser(QUIET=True)
    )
    st = parser.get_structure(label, str(path))
    if st is None:
        raise ValueError(f"FATAL: Biopython failed to parse structure '{path}'!")
    return st


def get_chain_checked(
    st: Structure.Structure, chain_id: str, context: str
) -> Chain.Chain:
    """Retrieves a chain from model 0 and narrows its runtime type to Chain.Chain."""
    model = st[0]
    if chain_id not in model:
        raise KeyError(f"FATAL: Chain '{chain_id}' missing in {context}!")
    chain = model[chain_id]
    if not isinstance(chain, Chain.Chain):
        raise TypeError(
            f"FATAL: Expected Chain for '{chain_id}' in {context}, got {type(chain).__name__}!"
        )
    return chain


def get_residue_checked(
    chain: Chain.Chain, res_id: tuple[str, int, str], context: str
) -> Residue:
    """Retrieves a residue from a chain and narrows its runtime type to Residue."""
    res = chain[res_id]
    if not isinstance(res, Residue):
        raise TypeError(
            f"FATAL: Expected Residue for {context}, got {type(res).__name__}!"
        )
    return res


def copy_residue_checked(
    chain: Chain.Chain, res_id: tuple[str, int, str], context: str
) -> Residue:
    """Copies a residue from a chain and narrows its runtime type to Residue."""
    copied = get_residue_checked(chain, res_id, context).copy()
    if not isinstance(copied, Residue):
        raise TypeError(
            f"FATAL: Expected Residue copy for {context}, got {type(copied).__name__}!"
        )
    return copied


def get_atom_checked(res: Residue, atom_name: str, context: str) -> Atom:
    """Retrieves an atom from a residue and narrows its runtime type to Atom."""
    atom = res[atom_name]
    if not isinstance(atom, Atom):
        raise TypeError(
            f"FATAL: Expected Atom '{atom_name}' in {context}, got {type(atom).__name__}!"
        )
    return atom


def get_pdb_sequence(chain: Chain.Chain) -> tuple[str, list[tuple[str, int, str]]]:
    """Extracts 1-letter amino acid sequence and PDB residue IDs from a chain."""
    modified_aa_3to1: dict[str, str] = {"MSE": "M", "CSE": "C"}
    seq: list[str] = []
    res_ids: list[tuple[str, int, str]] = []
    for raw_res in chain:
        if not isinstance(raw_res, Residue):
            continue
        if is_protein_residue(raw_res) and "CA" in raw_res:
            resname = raw_res.get_resname().strip().upper()
            if resname in protein_letters_3to1:
                seq.append(protein_letters_3to1[resname])
            elif resname in modified_aa_3to1:
                seq.append(modified_aa_3to1[resname])
            else:
                raise ValueError(
                    f"FATAL: Unrecognized amino acid residue '{resname}' in structure!"
                )
            res_ids.append(raw_res.get_id())
    return "".join(seq), res_ids


def resolve_chain_fasta(fasta_seq: str, target_chain_id: str) -> str:
    """Resolves the exact single-chain reference sequence from single- or multi-FASTA."""
    records: dict[str, str] = {}
    curr_id: str | None = None
    curr_lines: list[str] = []
    has_headers = False

    for raw_line in fasta_seq.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(">"):
            has_headers = True
            if curr_id is not None and curr_lines:
                records[curr_id] = "".join(curr_lines).upper()
            curr_id = line[1:].split()[0].strip()
            curr_lines = []
        else:
            curr_lines.append(line)
    if curr_id is not None and curr_lines:
        records[curr_id] = "".join(curr_lines).upper()

    if not has_headers:
        clean_raw = "".join(
            line.strip().upper() for line in fasta_seq.splitlines() if line.strip()
        )
        if not clean_raw:
            raise ValueError("FATAL: Empty FASTA sequence provided to loop healing!")
        return clean_raw

    if len(records) == 1:
        return next(iter(records.values()))
    if target_chain_id in records:
        return records[target_chain_id]
    raise KeyError(
        f"FATAL: Multi-FASTA has no matching record for target chain '{target_chain_id}'! "
        f"Available headers: {sorted(records.keys())}"
    )


def _split_pdb_blocks(
    pdb_res_ids: list[tuple[str, int, str]],
) -> list[tuple[int, int]]:
    """Splits resolved PDB residues into contiguous residue-number blocks [start, end)."""
    if not pdb_res_ids:
        return []
    blocks: list[tuple[int, int]] = []
    b_start = 0
    for idx in range(1, len(pdb_res_ids)):
        prev_het, prev_num, prev_ic = pdb_res_ids[idx - 1]
        cur_het, cur_num, cur_ic = pdb_res_ids[idx]
        if (
            cur_num != prev_num + 1
            or prev_ic != " "
            or cur_ic != " "
            or cur_het != prev_het
        ):
            blocks.append((b_start, idx))
            b_start = idx
    blocks.append((b_start, len(pdb_res_ids)))
    return blocks


def _build_pair_record(
    fasta_pos_0: int, pid: tuple[str, int, str]
) -> dict[str, int | str]:
    return {
        "fasta_resSeq": int(fasta_pos_0 + 1),
        "crystal_hetflag": str(pid[0]),
        "crystal_seq": int(pid[1]),
        "crystal_icode": str(pid[2]),
    }


def _try_exact_anchor_mapping(
    clean_fasta: str,
    pdb_seq: str,
    pdb_res_ids: list[tuple[str, int, str]],
    blocks: list[tuple[int, int]],
) -> list[dict[str, int | str]] | None:
    """Maps every resolved PDB residue 1-to-1 via the unique offset of the longest block."""
    if not blocks:
        return None
    anchor_start, anchor_end = max(blocks, key=lambda b: b[1] - b[0])
    anchor_seq = pdb_seq[anchor_start:anchor_end]
    first_hit = clean_fasta.find(anchor_seq)
    if first_hit < 0 or clean_fasta.find(anchor_seq, first_hit + 1) >= 0:
        return None

    offset = first_hit - pdb_res_ids[anchor_start][1]
    pairs: list[dict[str, int | str]] = []
    fasta_len = len(clean_fasta)
    for k, pid in enumerate(pdb_res_ids):
        if pid[2] != " ":
            return None
        f_pos = pid[1] + offset
        if f_pos < 0 or f_pos >= fasta_len or clean_fasta[f_pos] != pdb_seq[k]:
            return None
        pairs.append(_build_pair_record(f_pos, pid))
    return pairs


def _try_sequential_block_mapping(
    clean_fasta: str,
    pdb_seq: str,
    pdb_res_ids: list[tuple[str, int, str]],
    blocks: list[tuple[int, int]],
) -> list[dict[str, int | str]] | None:
    """Monotonically matches each contiguous PDB block verbatim inside clean_fasta."""
    cursor = 0
    pairs: list[dict[str, int | str]] = []
    for b_start, b_end in blocks:
        seg = pdb_seq[b_start:b_end]
        pos = clean_fasta.find(seg, cursor)
        if pos < 0:
            return None
        for idx in range(b_start, b_end):
            pairs.append(_build_pair_record(pos + (idx - b_start), pdb_res_ids[idx]))
        cursor = pos + len(seg)
    return pairs


def _align_semi_global_fallback(
    clean_fasta: str,
    pdb_seq: str,
    pdb_res_ids: list[tuple[str, int, str]],
) -> list[dict[str, int | str]]:
    """Semi-global fallback with free FASTA end gaps so terminal overhangs never pull residues."""
    aligner = Align.PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 4.0
    aligner.mismatch_score = -4.0
    aligner.target_end_gap_score = 0.0
    aligner.query_end_gap_score = -50.0
    aligner.query_internal_open_gap_score = -50.0
    aligner.query_internal_extend_gap_score = -10.0
    aligner.target_internal_open_gap_score = -15.0
    aligner.target_internal_extend_gap_score = -0.05

    best_alignment = aligner.align(clean_fasta, pdb_seq)[0]
    blocks_fasta = best_alignment.aligned[0]
    blocks_pdb = best_alignment.aligned[1]
    raw_pairs: list[dict[str, int | str]] = []
    for (f_start, f_end), (p_start, _p_end) in zip(
        blocks_fasta, blocks_pdb, strict=True
    ):
        for step in range(f_end - f_start):
            raw_pairs.append(
                _build_pair_record(f_start + step, pdb_res_ids[p_start + step])
            )
    return raw_pairs


def map_pdb_to_fasta(
    clean_fasta: str,
    pdb_seq: str,
    pdb_res_ids: list[tuple[str, int, str]],
) -> list[dict[str, int | str]]:
    """Maps resolved PDB residues onto reference FASTA using exact 1-to-1 matching first."""
    blocks = _split_pdb_blocks(pdb_res_ids)
    exact = _try_exact_anchor_mapping(clean_fasta, pdb_seq, pdb_res_ids, blocks)
    if exact is not None:
        return exact
    sequential = _try_sequential_block_mapping(
        clean_fasta, pdb_seq, pdb_res_ids, blocks
    )
    if sequential is not None:
        return sequential
    return _align_semi_global_fallback(clean_fasta, pdb_seq, pdb_res_ids)


def detect_structure_gaps(crystal_path: Path, fasta_seq: str) -> StructureGapReport:
    """Detects exact internal gaps and clamped FASTA range for the primary protein chain."""
    st = load_structure_checked(crystal_path, "struct")
    best_chain: Chain.Chain | None = None
    best_len = 0
    for raw_chain in st[0]:
        if not isinstance(raw_chain, Chain.Chain):
            continue
        seq, _ = get_pdb_sequence(raw_chain)
        if len(seq) > best_len:
            best_len = len(seq)
            best_chain = raw_chain

    if best_chain is None:
        raise ValueError(
            f"FATAL: No amino acids found in crystal structure {crystal_path}."
        )

    clean_fasta = resolve_chain_fasta(fasta_seq, str(best_chain.id))
    pdb_seq, pdb_res_ids = get_pdb_sequence(best_chain)
    raw_pairs = map_pdb_to_fasta(clean_fasta, pdb_seq, pdb_res_ids)
    if not raw_pairs:
        raise ValueError(
            f"FATAL: Failed to map any resolved residues of '{crystal_path}' onto FASTA!"
        )

    fasta_to_cryst_seq: dict[int, int] = {
        int(p["fasta_resSeq"]): int(p["crystal_seq"]) for p in raw_pairs
    }
    aligned_indices = sorted(fasta_to_cryst_seq.keys())
    first_resolved = aligned_indices[0]
    last_resolved = aligned_indices[-1]
    clamped_seq = clean_fasta[first_resolved - 1 : last_resolved]
    clamped_offset = first_resolved - 1

    internal_gaps: list[GapSpec] = []
    for idx in range(len(aligned_indices) - 1):
        left_f = aligned_indices[idx]
        right_f = aligned_indices[idx + 1]
        if right_f - left_f > 1:
            g_start = left_f + 1
            g_end = right_f - 1
            internal_gaps.append(
                GapSpec(
                    gap_idx=len(internal_gaps) + 1,
                    af2_start=g_start - clamped_offset,
                    af2_end=g_end - clamped_offset,
                    orig_start=g_start,
                    orig_end=g_end,
                    cryst_left=fasta_to_cryst_seq[left_f],
                    cryst_right=fasta_to_cryst_seq[right_f],
                    length=g_end - g_start + 1,
                    sequence=clean_fasta[g_start - 1 : g_end],
                )
            )

    clamped_pairs = tuple(
        {
            "af2_resSeq": int(p["fasta_resSeq"]) - clamped_offset,
            "crystal_hetflag": str(p["crystal_hetflag"]),
            "crystal_seq": int(p["crystal_seq"]),
            "crystal_icode": str(p["crystal_icode"]),
        }
        for p in raw_pairs
    )
    return StructureGapReport(
        chain_id=str(best_chain.id),
        clamped_seq=clamped_seq,
        first_resolved=first_resolved,
        last_resolved=last_resolved,
        internal_gaps=tuple(internal_gaps),
        superposition_pairs=clamped_pairs,
    )


def _split_segment_into_windows(
    seg_start: int,
    seg_end: int,
    seg_gaps: list[GapSpec],
    start_win_idx: int,
) -> list[InpaintWindow]:
    """Splits one oversized domain segment (> MAX_FULL_AF2_LEN) into bounded windows."""
    windows: list[InpaintWindow] = []
    cur_gaps: list[GapSpec] = [seg_gaps[0]]
    cur_start = max(seg_start, seg_gaps[0].af2_start - WINDOW_FLANK_AA)
    cur_end = min(seg_end, seg_gaps[0].af2_end + WINDOW_FLANK_AA)

    for g in seg_gaps[1:]:
        g_start = max(seg_start, g.af2_start - WINDOW_FLANK_AA)
        g_end = min(seg_end, g.af2_end + WINDOW_FLANK_AA)
        merged_end = max(cur_end, g_end)
        if merged_end - cur_start + 1 <= MAX_WINDOW_LEN:
            cur_gaps.append(g)
            cur_end = merged_end
        else:
            windows.append(
                InpaintWindow(
                    start_win_idx + len(windows), cur_start, cur_end, tuple(cur_gaps)
                )
            )
            cur_gaps = [g]
            cur_start = g_start
            cur_end = g_end

    windows.append(
        InpaintWindow(start_win_idx + len(windows), cur_start, cur_end, tuple(cur_gaps))
    )
    return windows


def plan_domain_and_window_inpainting(
    fasta_len: int,
    all_gaps: tuple[GapSpec, ...],
    selected_gap_keys: set[tuple[int, int]],
) -> list[InpaintWindow]:
    """
    Splits `[1..fasta_len]` at intentionally skipped (unselected) gaps into physical
    domains. Only domains containing >= 1 selected gap are scheduled for ColabFold:
      - If domain length <= MAX_FULL_AF2_LEN: predicted whole in a single ColabFold pass.
      - If domain length > MAX_FULL_AF2_LEN: partitioned into bounded windows <= MAX_WINDOW_LEN.
    """
    skipped_gaps = [
        g for g in all_gaps if (g.orig_start, g.orig_end) not in selected_gap_keys
    ]
    selected_gaps = [
        g for g in all_gaps if (g.orig_start, g.orig_end) in selected_gap_keys
    ]
    if not selected_gaps:
        return []

    domains: list[tuple[int, int]] = []
    dom_start = 1
    for sk in sorted(skipped_gaps, key=lambda g: g.af2_start):
        if sk.af2_start - 1 >= dom_start:
            domains.append((dom_start, sk.af2_start - 1))
        dom_start = sk.af2_end + 1
    if dom_start <= fasta_len:
        domains.append((dom_start, fasta_len))

    windows: list[InpaintWindow] = []
    for seg_start, seg_end in domains:
        seg_gaps = [
            g
            for g in selected_gaps
            if g.af2_start >= seg_start and g.af2_end <= seg_end
        ]
        if not seg_gaps:
            continue
        if seg_end - seg_start + 1 <= MAX_FULL_AF2_LEN:
            windows.append(
                InpaintWindow(len(windows), seg_start, seg_end, tuple(seg_gaps))
            )
        else:
            windows.extend(
                _split_segment_into_windows(seg_start, seg_end, seg_gaps, len(windows))
            )
    return windows
