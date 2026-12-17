"""Combat-grade tests for sbdd.domain.chem.gaps (PDB-to-FASTA mapping, gap detection, domain/window planning)."""

from __future__ import annotations

from pathlib import Path
from typing import Final

import pytest

from sbdd.domain.chem.gaps import (
    MAX_FULL_AF2_LEN,
    MAX_WINDOW_LEN,
    WINDOW_FLANK_AA,
    GapSpec,
    copy_residue_checked,
    detect_structure_gaps,
    get_atom_checked,
    get_chain_checked,
    get_pdb_sequence,
    get_residue_checked,
    load_structure_checked,
    map_pdb_to_fasta,
    plan_domain_and_window_inpainting,
    resolve_chain_fasta,
)

_AA1_TO_AA3_PAIRS: Final[tuple[tuple[str, str], ...]] = (
    ("A", "ALA"),
    ("C", "CYS"),
    ("D", "ASP"),
    ("E", "GLU"),
    ("F", "PHE"),
    ("G", "GLY"),
    ("H", "HIS"),
    ("I", "ILE"),
    ("K", "LYS"),
    ("L", "LEU"),
    ("M", "MET"),
    ("N", "ASN"),
    ("P", "PRO"),
    ("Q", "GLN"),
    ("R", "ARG"),
    ("S", "SER"),
    ("T", "THR"),
    ("V", "VAL"),
    ("W", "TRP"),
    ("Y", "TYR"),
)
_EXPECTED_TWO_GAPS: Final[int] = 2
_EXPECTED_TWO_WINDOWS: Final[int] = 2
_EXPECTED_FIRST_RESOLVED: Final[int] = 4
_EXPECTED_LAST_RESOLVED: Final[int] = 18
_EXPECTED_GAP1_ORIG_START: Final[int] = 8
_EXPECTED_GAP1_ORIG_END: Final[int] = 10
_EXPECTED_GAP1_LEN: Final[int] = 3
_EXPECTED_GAP2_ORIG_START: Final[int] = 14
_EXPECTED_GAP2_ORIG_END: Final[int] = 15
_EXPECTED_GAP2_LEN: Final[int] = 2
_EXPECTED_DOMAIN_LEN: Final[int] = 500
_EXPECTED_OVERSIZED_LEN: Final[int] = 1400
_EXPECTED_GAP1_CRYST_LEFT: Final[int] = 107
_EXPECTED_GAP1_CRYST_RIGHT: Final[int] = 111
_EXPECTED_FIRST_DOMAIN_END: Final[int] = 249


def _write_ca_pdb(
    pdb_path: Path,
    chains: list[tuple[str, list[tuple[int, str, str]]]],
) -> None:
    """Writes a minimal valid PDB containing CA atoms (and optional HETATM records)."""
    lines: list[str] = []
    atom_serial = 1
    for chain_id, residues in chains:
        for resseq, resname, record_type in residues:
            x = float(atom_serial) * 1.5
            atom_name = " O  " if resname == "HOH" else " CA "
            elem = "O" if resname == "HOH" else "C"
            lines.append(
                f"{record_type:<6s}{atom_serial:5d} {atom_name} {resname:>3s} "
                f"{chain_id:1s}{resseq:4d}    {x:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00 20.00           {elem:>2s}"
            )
            atom_serial += 1
        lines.append("TER")
    lines.append("END")
    pdb_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.mark.parametrize(
    ("raw_fasta", "chain_id", "expected"),
    [
        ("  acde \n fgh ", "A", "ACDEFGH"),
        (">single_target\nMKTLL\nVAA", "B", "MKTLLVAA"),
        (">A chain A\nACDE\n>B chain B\nFGHI\n", "B", "FGHI"),
    ],
)
def test_resolve_chain_fasta_valid_cases(
    raw_fasta: str, chain_id: str, expected: str
) -> None:
    assert resolve_chain_fasta(raw_fasta, chain_id) == expected


def test_resolve_chain_fasta_fail_fast_errors() -> None:
    with pytest.raises(ValueError, match="Empty FASTA sequence"):
        resolve_chain_fasta("   \n\n  ", "A")

    multi = ">A\nACDE\n>B\nFGHI\n"
    with pytest.raises(KeyError, match="no matching record for target chain 'C'"):
        resolve_chain_fasta(multi, "C")


def test_structure_checked_helpers_and_modified_residues(tmp_path: Path) -> None:
    pdb_path = tmp_path / "modified.pdb"
    _write_ca_pdb(
        pdb_path,
        [
            (
                "A",
                [
                    (10, "ALA", "ATOM"),
                    (11, "MSE", "HETATM"),
                    (12, "CSE", "HETATM"),
                    (13, "GLY", "ATOM"),
                    (99, "HOH", "HETATM"),
                ],
            )
        ],
    )
    st = load_structure_checked(pdb_path, "mod")
    chain_a = get_chain_checked(st, "A", "unit-test")
    seq, res_ids = get_pdb_sequence(chain_a)
    assert seq == "AMCG"
    assert [r[1] for r in res_ids] == [10, 11, 12, 13]

    res10 = get_residue_checked(chain_a, (" ", 10, " "), "res10")
    atom_ca = get_atom_checked(res10, "CA", "res10.CA")
    assert atom_ca.get_name() == "CA"

    copied = copy_residue_checked(chain_a, (" ", 10, " "), "copy10")
    assert copied is not res10
    assert copied.get_resname() == "ALA"

    with pytest.raises(KeyError, match="Chain 'Z' missing"):
        get_chain_checked(st, "Z", "unit-test")


def test_map_pdb_to_fasta_all_three_tiers() -> None:
    fasta = "MMM" + "ACDEFGHIKLMNPQRSTVWY" + "GGG"

    # Tier 1: exact unique anchor mapping (contiguous PDB offset with internal gap)
    pdb_seq_t1 = "ACDE" + "IKLMNP"
    res_ids_t1 = [
        (" ", 104, " "),
        (" ", 105, " "),
        (" ", 106, " "),
        (" ", 107, " "),
        (" ", 111, " "),
        (" ", 112, " "),
        (" ", 113, " "),
        (" ", 114, " "),
        (" ", 115, " "),
        (" ", 116, " "),
    ]
    pairs_t1 = map_pdb_to_fasta(fasta, pdb_seq_t1, res_ids_t1)
    assert [p["fasta_resSeq"] for p in pairs_t1] == [4, 5, 6, 7, 11, 12, 13, 14, 15, 16]

    # Tier 2: non-linear PDB numbering jump across blocks -> exact anchor fails, sequential succeeds
    res_ids_t2 = [
        (" ", 1, " "),
        (" ", 2, " "),
        (" ", 3, " "),
        (" ", 4, " "),
        (" ", 500, " "),
        (" ", 501, " "),
        (" ", 502, " "),
        (" ", 503, " "),
        (" ", 504, " "),
        (" ", 505, " "),
    ]
    pairs_t2 = map_pdb_to_fasta(fasta, pdb_seq_t1, res_ids_t2)
    assert [p["fasta_resSeq"] for p in pairs_t2] == [4, 5, 6, 7, 11, 12, 13, 14, 15, 16]

    # Tier 3: single-point mutation (F->W) -> semi-global fallback maps all residues cleanly
    pdb_seq_t3 = "ACDEWGHIKLM"
    res_ids_t3 = [(" ", idx, " ") for idx in range(1, len(pdb_seq_t3) + 1)]
    pairs_t3 = map_pdb_to_fasta(fasta, pdb_seq_t3, res_ids_t3)
    assert [p["fasta_resSeq"] for p in pairs_t3] == list(range(4, 4 + len(pdb_seq_t3)))


def test_detect_structure_gaps_multichain_clamping_and_empty_fail_fast(
    tmp_path: Path,
) -> None:
    # Full reference FASTA (20 aa): positions 1..3 N-term overhang, 19..20 C-term overhang
    # Resolved in chain B: 4..7 (DEFG), gap1 8..10 (HIK), 11..13 (LMN), gap2 14..15 (PQ), 16..18 (RST)
    aa1_to_aa3: dict[str, str] = dict(_AA1_TO_AA3_PAIRS)
    full_seq = "ACDEFGHIKLMNPQRSTVWY"
    chain_b_res = [
        (res_i + 100, aa1_to_aa3[full_seq[res_i - 1]], "ATOM")
        for res_i in [4, 5, 6, 7, 11, 12, 13, 16, 17, 18]
    ]
    chain_a_short = [
        (1, "ALA", "ATOM"),
        (2, "GLY", "ATOM"),
    ]
    pdb_path = tmp_path / "gapped.pdb"
    _write_ca_pdb(pdb_path, [("A", chain_a_short), ("B", chain_b_res)])

    report = detect_structure_gaps(pdb_path, f">A\nAG\n>B\n{full_seq}\n")
    assert report.chain_id == "B"
    assert report.first_resolved == _EXPECTED_FIRST_RESOLVED
    assert report.last_resolved == _EXPECTED_LAST_RESOLVED
    assert report.clamped_seq == full_seq[3:18]
    assert len(report.internal_gaps) == _EXPECTED_TWO_GAPS

    g1, g2 = report.internal_gaps
    assert g1.gap_idx == 1
    assert g1.orig_start == _EXPECTED_GAP1_ORIG_START
    assert g1.orig_end == _EXPECTED_GAP1_ORIG_END
    assert g1.length == _EXPECTED_GAP1_LEN
    assert g1.sequence == "IKL"
    assert g1.af2_start == _EXPECTED_GAP1_ORIG_START - (_EXPECTED_FIRST_RESOLVED - 1)
    assert g1.cryst_left == _EXPECTED_GAP1_CRYST_LEFT
    assert g1.cryst_right == _EXPECTED_GAP1_CRYST_RIGHT

    assert g2.gap_idx == _EXPECTED_TWO_GAPS
    assert g2.orig_start == _EXPECTED_GAP2_ORIG_START
    assert g2.orig_end == _EXPECTED_GAP2_ORIG_END
    assert g2.length == _EXPECTED_GAP2_LEN
    assert g2.sequence == "QR"

    assert len(report.superposition_pairs) == len(chain_b_res)
    assert report.superposition_pairs[0]["af2_resSeq"] == 1

    water_only = tmp_path / "water_only.pdb"
    _write_ca_pdb(water_only, [("A", [(1, "HOH", "HETATM")])])
    with pytest.raises(ValueError, match="No amino acids found"):
        detect_structure_gaps(water_only, full_seq)


def test_plan_domain_and_window_inpainting_whole_split_and_oversized() -> None:
    # 1. Domain <= MAX_FULL_AF2_LEN with 1 selected gap and 1 skipped IDR gap
    g_small = GapSpec(
        gap_idx=1,
        af2_start=80,
        af2_end=89,
        orig_start=80,
        orig_end=89,
        cryst_left=79,
        cryst_right=90,
        length=10,
        sequence="A" * 10,
    )
    g_idr_skip = GapSpec(
        gap_idx=2,
        af2_start=250,
        af2_end=310,
        orig_start=250,
        orig_end=310,
        cryst_left=249,
        cryst_right=311,
        length=61,
        sequence="G" * 61,
    )
    all_two = (g_small, g_idr_skip)

    assert plan_domain_and_window_inpainting(_EXPECTED_DOMAIN_LEN, all_two, set()) == []

    wins = plan_domain_and_window_inpainting(
        _EXPECTED_DOMAIN_LEN, all_two, {(80, 89)}
    )
    assert len(wins) == 1
    assert wins[0].start == 1
    assert wins[0].end == _EXPECTED_FIRST_DOMAIN_END
    assert wins[0].gaps == (g_small,)

    # 2. Oversized domain (> MAX_FULL_AF2_LEN): two close gaps merge, distant gap splits
    assert _EXPECTED_OVERSIZED_LEN > MAX_FULL_AF2_LEN
    g_a = GapSpec(1, 150, 160, 150, 160, 149, 161, 11, "A" * 11)
    g_b = GapSpec(2, 300, 310, 300, 310, 299, 311, 11, "A" * 11)
    g_far = GapSpec(3, 1100, 1115, 1100, 1115, 1099, 1116, 16, "A" * 16)
    oversized_wins = plan_domain_and_window_inpainting(
        _EXPECTED_OVERSIZED_LEN,
        (g_a, g_b, g_far),
        {(150, 160), (300, 310), (1100, 1115)},
    )
    assert len(oversized_wins) == _EXPECTED_TWO_WINDOWS
    w0, w1 = oversized_wins
    assert w0.start == 150 - WINDOW_FLANK_AA
    assert w0.end == 310 + WINDOW_FLANK_AA
    assert w0.end - w0.start + 1 <= MAX_WINDOW_LEN
    assert w0.gaps == (g_a, g_b)
    assert w1.start == 1100 - WINDOW_FLANK_AA
    assert w1.end == 1115 + WINDOW_FLANK_AA
    assert w1.gaps == (g_far,)
