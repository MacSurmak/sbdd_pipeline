#!/usr/bin/env python3
"""
=========================================================================================
MODULE: workers.heal.loop_inpaint
=========================================================================================
ARCHITECTURAL ROLE:
  Atomic GPU worker driver for surgical protein loop healing (ColabFold + OpenMM) inside
  the `colabfold_python` Apptainer container. Executes gap detection, template clamping,
  loop grafting, OpenMM seam relaxation, and HETATM restoration in-process while invoking
  `colabfold_batch` as an isolated binary subprocess.
=========================================================================================
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from Bio.PDB import Chain, Model, Structure
from Bio.PDB.Atom import Atom
from Bio.PDB.PDBIO import PDBIO
from Bio.PDB.Residue import Residue
from Bio.PDB.Superimposer import Superimposer
from colabfold.batch import convert_pdb_to_mmcif
from openmm import CustomExternalForce, LangevinMiddleIntegrator
from openmm.app import ForceField, HBonds, NoCutoff, PDBFile, Simulation
from pdbfixer import PDBFixer

from sbdd.domain.chem.gaps import (
    GapSpec,
    InpaintWindow,
    StructureGapReport,
    copy_residue_checked,
    detect_structure_gaps,
    get_atom_checked,
    get_chain_checked,
    get_residue_checked,
    is_protein_residue,
    load_structure_checked,
    plan_domain_and_window_inpainting,
)


def _parse_selected_gaps(
    raw_json: str, all_gaps: tuple[GapSpec, ...]
) -> set[tuple[int, int]]:
    """Parses and validates `--heal_gaps` JSON array against detected internal gaps."""
    raw_list = json.loads(raw_json)
    if not isinstance(raw_list, list):
        raise ValueError(
            f"FATAL: --heal_gaps must be a JSON list of [orig_start, orig_end] pairs, got {type(raw_list).__name__}!"
        )
    valid_keys = {(g.orig_start, g.orig_end) for g in all_gaps}
    selected: set[tuple[int, int]] = set()
    for entry in raw_list:
        if not isinstance(entry, list) or len(entry) != 2:
            raise ValueError(f"FATAL: Invalid gap pair in --heal_gaps: {entry!r}")
        key = (int(entry[0]), int(entry[1]))
        if key not in valid_keys:
            raise ValueError(
                f"FATAL: Requested gap {key} not found in detected gaps {sorted(valid_keys)}!"
            )
        selected.add(key)
    return selected


def _split_crystal_protein_hetatm(
    crystal_path: Path,
    out_protein: Path,
    out_hetatm: Path,
) -> None:
    """Separates protein-only and HETATM-only PDB files from the raw input structure."""
    st = load_structure_checked(crystal_path, "struct")
    prot_st = Structure.Structure("prot")
    prot_model = Model.Model(0)
    het_st = Structure.Structure("het")
    het_model = Model.Model(0)
    for raw_chain in st[0]:
        if not isinstance(raw_chain, Chain.Chain):
            continue
        p_chain = Chain.Chain(raw_chain.id)
        h_chain = Chain.Chain(raw_chain.id)
        for raw_res in raw_chain:
            if not isinstance(raw_res, Residue):
                continue
            copied = copy_residue_checked(
                raw_chain, raw_res.get_id(), f"split {raw_chain.id}"
            )
            if is_protein_residue(raw_res):
                p_chain.add(copied)
            else:
                h_chain.add(copied)
        if len(p_chain) > 0:
            prot_model.add(p_chain)
        if len(h_chain) > 0:
            het_model.add(h_chain)
    prot_st.add(prot_model)
    het_st.add(het_model)
    io = PDBIO()
    io.set_structure(prot_st)
    io.save(str(out_protein))
    io.set_structure(het_st)
    io.save(str(out_hetatm))


def _prepare_window_template(
    protein_pdb: Path,
    target_chain_id: str,
    clamped_seq: str,
    af2_to_cryst: dict[int, tuple[str, int, str]],
    win: InpaintWindow,
    work_dir: Path,
) -> tuple[Path, Path]:
    """Writes window-scoped query.fasta and custom_templates/tmpl.cif for ColabFold."""
    templates_dir = work_dir / "custom_templates"
    templates_dir.mkdir(parents=True, exist_ok=True)
    query_fasta = work_dir / "query.fasta"
    win_seq = clamped_seq[win.start - 1 : win.end]
    query_fasta.write_text(f">tmpl\n{win_seq}\n", encoding="utf-8")

    st = load_structure_checked(protein_pdb, "tmpl")
    src_chain = get_chain_checked(st, target_chain_id, str(protein_pdb))
    tmpl_st = Structure.Structure("tmpl")
    tmpl_model = Model.Model(0)
    tmpl_chain = Chain.Chain("A")
    for global_idx in range(win.start, win.end + 1):
        if global_idx in af2_to_cryst:
            c_res_id = af2_to_cryst[global_idx]
            if c_res_id in src_chain:
                res_copy = copy_residue_checked(
                    src_chain, c_res_id, f"template index {global_idx}"
                )
                res_copy.id = (" ", global_idx - win.start + 1, " ")
                tmpl_chain.add(res_copy)
    tmpl_model.add(tmpl_chain)
    tmpl_st.add(tmpl_model)

    tmpl_pdb = templates_dir / "tmpl.pdb"
    io = PDBIO()
    io.set_structure(tmpl_st)
    io.save(str(tmpl_pdb))
    convert_pdb_to_mmcif(tmpl_pdb)
    tmpl_pdb.unlink()
    return query_fasta, templates_dir


def _canonicalize_modified_residue(res: Residue) -> Residue:
    """Normalizes MSE -> MET and CSE -> CYS in-place on a copied residue for Amber/OpenMM."""
    rname = res.get_resname().strip().upper()
    if rname == "MSE":
        res.resname = "MET"
        for atom in res:
            if atom.name.strip().upper() == "SE":
                atom.name = "SD"
                atom.fullname = " SD "
                atom.element = "S"
    elif rname == "CSE":
        res.resname = "CYS"
        for atom in res:
            if atom.name.strip().upper() == "SE":
                atom.name = "SG"
                atom.fullname = " SG "
                atom.element = "S"
    return res


def _collect_stem_atoms(
    c_chain: Chain.Chain,
    a_chain: Chain.Chain,
    af2_to_cryst: dict[int, tuple[str, int, str]],
    stem_indices: list[int],
    win_offset: int,
) -> tuple[list[Atom], list[Atom]]:
    """Collects matched N/CA/C stem backbone atoms between crystal and window AF2 model."""
    c_atoms: list[Atom] = []
    a_atoms: list[Atom] = []
    for idx in stem_indices:
        c_res_id = af2_to_cryst[idx]
        a_res_id = (" ", idx - win_offset, " ")
        if c_res_id not in c_chain or a_res_id not in a_chain:
            continue
        c_res = get_residue_checked(c_chain, c_res_id, f"crystal stem {idx}")
        a_res = get_residue_checked(a_chain, a_res_id, f"af2 stem {idx}")
        for aname in ("N", "CA", "C"):
            if aname in c_res and aname in a_res:
                c_atoms.append(get_atom_checked(c_res, aname, f"crystal stem {idx}"))
                a_atoms.append(get_atom_checked(a_res, aname, f"af2 stem {idx}"))
    return c_atoms, a_atoms


def _graft_one_gap(
    c_chain: Chain.Chain,
    a_chain: Chain.Chain,
    af2_to_cryst: dict[int, tuple[str, int, str]],
    win: InpaintWindow,
    gap: GapSpec,
    loop_transformed_residues: dict[int, Residue],
) -> str:
    """Locally superimposes and extracts one selected loop gap from a ColabFold window model."""
    win_offset = win.start - 1
    start = gap.af2_start
    end = gap.af2_end

    n_stems = [
        start - off
        for off in range(1, 5)
        if (start - off) in af2_to_cryst and (start - off) >= win.start
    ]
    c_stems = [
        end + off
        for off in range(1, 5)
        if (end + off) in af2_to_cryst and (end + off) <= win.end
    ]
    if len(n_stems) >= 2 and len(c_stems) >= 2:
        c_stem_atoms, a_stem_atoms = _collect_stem_atoms(
            c_chain, a_chain, af2_to_cryst, n_stems + c_stems, win_offset
        )
        if len(c_stem_atoms) >= 12:
            local_imposer = Superimposer()
            local_imposer.set_atoms(c_stem_atoms, a_stem_atoms)
            rotran = local_imposer.rotran
            if rotran is None:
                raise RuntimeError(
                    f"FATAL: Superimposer failed to compute rotran for loop [{start}-{end}]!"
                )
            for r_idx in range(start, end + 1):
                a_res_id = (" ", r_idx - win_offset, " ")
                if a_res_id in a_chain:
                    res_copy = copy_residue_checked(a_chain, a_res_id, f"loop {r_idx}")
                    for atom in res_copy:
                        atom.coord = np.dot(atom.coord, rotran[0]) + rotran[1]
                    loop_transformed_residues[r_idx] = res_copy
            return (
                f"Loop [{gap.cryst_left}..{gap.cryst_right}] ({gap.length} aa): "
                f"Grafted with local stem RMSD {local_imposer.rms:.4f} A"
            )

    for r_idx in range(start, end + 1):
        a_res_id = (" ", r_idx - win_offset, " ")
        if a_res_id in a_chain:
            loop_transformed_residues[r_idx] = copy_residue_checked(
                a_chain, a_res_id, f"region {r_idx}"
            )
    return (
        f"Region [{gap.cryst_left}..{gap.cryst_right}] ({gap.length} aa): "
        "Preserved with window global alignment."
    )


def _graft_single_window(
    c_chain: Chain.Chain,
    af2_model_pdb: Path,
    af2_to_cryst: dict[int, tuple[str, int, str]],
    win: InpaintWindow,
    loop_transformed_residues: dict[int, Residue],
) -> list[str]:
    """Superimposes one ColabFold domain/window onto crystal coordinates and extracts its loops."""
    af2_st = load_structure_checked(af2_model_pdb, f"af2_w{win.win_idx}")
    first_chain = next(iter(af2_st.get_chains()))
    if not isinstance(first_chain, Chain.Chain):
        raise TypeError(
            f"FATAL: Expected Chain in {af2_model_pdb}, got {type(first_chain).__name__}!"
        )
    a_chain = first_chain
    win_offset = win.start - 1

    c_atoms_win: list[Atom] = []
    a_atoms_win: list[Atom] = []
    for global_idx in range(win.start, win.end + 1):
        if global_idx not in af2_to_cryst:
            continue
        c_res_id = af2_to_cryst[global_idx]
        a_res_id = (" ", global_idx - win_offset, " ")
        if c_res_id not in c_chain or a_res_id not in a_chain:
            continue
        c_res = get_residue_checked(c_chain, c_res_id, f"crystal CA {global_idx}")
        a_res = get_residue_checked(a_chain, a_res_id, f"af2 CA {global_idx}")
        if "CA" in c_res and "CA" in a_res:
            c_atoms_win.append(get_atom_checked(c_res, "CA", f"crystal {global_idx}"))
            a_atoms_win.append(get_atom_checked(a_res, "CA", f"af2 {global_idx}"))

    global_imposer = Superimposer()
    global_imposer.set_atoms(c_atoms_win, a_atoms_win)
    global_imposer.apply(af2_st.get_atoms())
    report_lines = [
        f"Window {win.win_idx} [{win.start}-{win.end}] ({win.end - win.start + 1} aa) "
        f"Core CA RMSD: {global_imposer.rms:.4f} A"
    ]
    for gap in win.gaps:
        report_lines.append(
            _graft_one_gap(
                c_chain, a_chain, af2_to_cryst, win, gap, loop_transformed_residues
            )
        )
    return report_lines


def _insert_ter_at_chain_breaks(pdb_path: Path, target_chain_id: str) -> None:
    """Inserts TER records across intentionally skipped residue breaks so OpenMM never bonds them."""
    out_lines: list[str] = []
    prev_res_seq: int | None = None
    for line in pdb_path.read_text(encoding="utf-8").splitlines(keepends=True):
        if line.startswith("ATOM") and line[21:22] == target_chain_id:
            cur_res_seq = int(line[22:26].strip())
            if prev_res_seq is not None and cur_res_seq - prev_res_seq > 1:
                out_lines.append("TER\n")
            prev_res_seq = cur_res_seq
        elif line.startswith("TER"):
            prev_res_seq = None
        out_lines.append(line)
    pdb_path.write_text("".join(out_lines), encoding="utf-8")


def graft_windows_onto_crystal(
    crystal_pdb: Path,
    window_models: list[tuple[InpaintWindow, Path]],
    report: StructureGapReport,
    selected_gap_keys: set[tuple[int, int]],
    out_pdb: Path,
) -> str:
    """Assembles the stitched protein PDB from crystal coordinates and all ColabFold windows."""
    crystal_st = load_structure_checked(crystal_pdb, "crystal")
    target_chain_id = report.chain_id
    c_chain = get_chain_checked(crystal_st, target_chain_id, str(crystal_pdb))
    af2_to_cryst: dict[int, tuple[str, int, str]] = {
        int(p["af2_resSeq"]): (
            str(p["crystal_hetflag"]),
            int(p["crystal_seq"]),
            str(p["crystal_icode"]),
        )
        for p in report.superposition_pairs
    }

    loop_transformed_residues: dict[int, Residue] = {}
    report_lines: list[str] = []
    for win, af2_model_pdb in window_models:
        report_lines.extend(
            _graft_single_window(
                c_chain, af2_model_pdb, af2_to_cryst, win, loop_transformed_residues
            )
        )

    for g in report.internal_gaps:
        if (g.orig_start, g.orig_end) not in selected_gap_keys:
            report_lines.append(
                f"Skipped [{g.cryst_left}..{g.cryst_right}] ({g.length} aa): "
                "Left unhealed per user selection (TER inserted for ACE/NME capping)."
            )

    hybrid_st = Structure.Structure("hybrid")
    hybrid_model = Model.Model(0)
    hybrid_chain = Chain.Chain(target_chain_id)
    hybrid_model.add(hybrid_chain)
    hybrid_st.add(hybrid_model)

    for i in range(1, len(report.clamped_seq) + 1):
        if i in loop_transformed_residues:
            res = loop_transformed_residues[i]
            res.id = (" ", i, " ")
            hybrid_chain.add(res)
        elif i in af2_to_cryst and af2_to_cryst[i] in c_chain:
            c_copy = copy_residue_checked(c_chain, af2_to_cryst[i], f"crystal {i}")
            res = _canonicalize_modified_residue(c_copy)
            res.id = (" ", i, " ")
            hybrid_chain.add(res)

    for raw_other in crystal_st[0]:
        if not isinstance(raw_other, Chain.Chain) or raw_other.id == target_chain_id:
            continue
        chain_copy = Chain.Chain(raw_other.id)
        for raw_res in raw_other:
            if not isinstance(raw_res, Residue):
                continue
            orig_copy = copy_residue_checked(
                raw_other, raw_res.get_id(), f"chain {raw_other.id}"
            )
            res_copy = _canonicalize_modified_residue(orig_copy)
            if raw_res.get_resname().strip().upper() in ("MSE", "CSE"):
                res_copy.id = (" ", raw_res.get_id()[1], raw_res.get_id()[2])
            chain_copy.add(res_copy)
        hybrid_model.add(chain_copy)

    io = PDBIO()
    io.set_structure(hybrid_st)
    io.save(str(out_pdb))
    _insert_ter_at_chain_breaks(out_pdb, target_chain_id)
    return "\n".join(report_lines) + "\n"


def heal_seams_openmm(
    stitched_pdb: Path,
    target_chain_id: str,
    healed_gaps: list[GapSpec],
    out_pdb: Path,
) -> str:
    """Relaxes only the grafted loop residues and +/-2 seam neighbors using OpenMM."""
    relax_residues: set[int] = set()
    for g in healed_gaps:
        for i in range(g.af2_start - 2, g.af2_end + 3):
            relax_residues.add(i)

    fixer = PDBFixer(filename=str(stitched_pdb))
    fixer.missingResidues = {}
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(7.4)

    forcefield = ForceField("amber14-all.xml", "implicit/obc2.xml")
    system = forcefield.createSystem(
        fixer.topology, nonbondedMethod=NoCutoff, constraints=HBonds
    )

    force = CustomExternalForce("k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
    force.addGlobalParameter("k", 10000.0)
    force.addPerParticleParameter("x0")
    force.addPerParticleParameter("y0")
    force.addPerParticleParameter("z0")

    restrained = 0
    for atom in fixer.topology.atoms():
        raw_res_id = str(atom.residue.id).strip()
        if not raw_res_id.lstrip("-").isdigit():
            raise ValueError(
                f"FATAL: Non-numeric residue ID '{raw_res_id}' encountered in {stitched_pdb}!"
            )
        res_id = int(raw_res_id)
        is_target_relax = (
            str(atom.residue.chain.id) == target_chain_id and res_id in relax_residues
        )
        if not is_target_relax and atom.element.symbol != "H":
            pos = fixer.positions[atom.index]
            force.addParticle(atom.index, (pos[0], pos[1], pos[2]))
            restrained += 1

    system.addForce(force)
    integrator = LangevinMiddleIntegrator(300.0, 1.0, 0.002)
    simulation = Simulation(fixer.topology, system, integrator)
    simulation.context.setPositions(fixer.positions)
    simulation.minimizeEnergy(maxIterations=2000)

    state = simulation.context.getState(getPositions=True)
    with open(out_pdb, "w", encoding="utf-8") as f:
        PDBFile.writeFile(simulation.topology, state.getPositions(), f, keepIds=True)
    return f"OpenMM Relaxation Complete. Restrained {restrained} heavy atoms.\n"


def restore_complex_hetatm(
    healed_pdb: Path, hetatm_pdb: Path, out_pdb: Path
) -> None:
    healed_lines = [
        line
        for line in healed_pdb.read_text(encoding="utf-8").splitlines(keepends=True)
        if line.startswith(("ATOM", "TER"))
    ]
    het_lines = [
        line
        for line in hetatm_pdb.read_text(encoding="utf-8").splitlines(keepends=True)
        if line.startswith(("ATOM", "HETATM"))
    ]

    with open(out_pdb, "w", encoding="utf-8") as f:
        f.writelines(healed_lines)
        if healed_lines and not healed_lines[-1].startswith("TER"):
            f.write("TER\n")
        f.writelines(het_lines)
        f.write("END\n")


def _dump_colabfold_diagnostics(
    af2_dir: Path,
    res: subprocess.CompletedProcess[str],
    clamped_fasta: Path,
) -> None:
    """Emits full ColabFold stdout, stderr, directory listing, and log.txt tail to stderr."""
    seq_len = sum(
        len(line.strip())
        for line in clamped_fasta.read_text(encoding="utf-8").splitlines()
        if not line.startswith(">")
    )
    dir_listing = sorted(os.listdir(af2_dir)) if af2_dir.exists() else []
    log_tail = ""
    log_path = af2_dir / "log.txt"
    if log_path.exists() and log_path.is_file():
        log_lines = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        log_tail = "\n".join(log_lines[-80:])
    print(
        "=== COLABFOLD FAILURE DIAGNOSTICS ===\n"
        f"Clamped sequence length: {seq_len} aa\n"
        f"Exit code: {res.returncode}\n"
        f"af2_output files: {dir_listing}\n"
        f"--- COLABFOLD STDOUT ---\n{res.stdout}\n"
        f"--- COLABFOLD STDERR ---\n{res.stderr}\n"
        f"--- af2_output/log.txt (tail) ---\n{log_tail}\n"
        "=====================================",
        file=sys.stderr,
        flush=True,
    )


def _locate_rank001_pdb(
    af2_dir: Path,
    res: subprocess.CompletedProcess[str],
    clamped_fasta: Path,
) -> Path:
    if af2_dir.exists():
        for fname in sorted(os.listdir(af2_dir)):
            if "rank_001" in fname and fname.endswith(".pdb"):
                cand = af2_dir / fname
                if cand.is_file() and cand.stat().st_size > 0:
                    return cand
    _dump_colabfold_diagnostics(af2_dir, res, clamped_fasta)
    raise FileNotFoundError(
        f"FATAL: No rank_001 PDB model generated by ColabFold in {af2_dir}!"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Execute atomic protein loop healing pipeline in-process"
    )
    parser.add_argument("--crystal", required=True)
    parser.add_argument("--fasta_seq", required=True)
    parser.add_argument("--heal_gaps", required=True)
    parser.add_argument("--out_pdb", default="final_complex.pdb")
    parser.add_argument("--out_report", default="healing_report.txt")
    args = parser.parse_args()

    crystal_path = Path(args.crystal).resolve()
    protein_pdb = Path("protein_only.pdb")
    hetatm_pdb = Path("hetatm_only.pdb")
    _split_crystal_protein_hetatm(crystal_path, protein_pdb, hetatm_pdb)

    report = detect_structure_gaps(crystal_path, str(args.fasta_seq))
    selected_gap_keys = _parse_selected_gaps(str(args.heal_gaps), report.internal_gaps)
    healed_gaps = [
        g for g in report.internal_gaps if (g.orig_start, g.orig_end) in selected_gap_keys
    ]
    windows = plan_domain_and_window_inpainting(
        len(report.clamped_seq), report.internal_gaps, selected_gap_keys
    )
    af2_to_cryst: dict[int, tuple[str, int, str]] = {
        int(p["af2_resSeq"]): (
            str(p["crystal_hetflag"]),
            int(p["crystal_seq"]),
            str(p["crystal_icode"]),
        )
        for p in report.superposition_pairs
    }

    window_models: list[tuple[InpaintWindow, Path]] = []
    for win in windows:
        win_dir = Path(f"af2_win_{win.win_idx}")
        af2_out_dir = win_dir / "af2_output"
        query_fasta, templates_dir = _prepare_window_template(
            protein_pdb=protein_pdb,
            target_chain_id=report.chain_id,
            clamped_seq=report.clamped_seq,
            af2_to_cryst=af2_to_cryst,
            win=win,
            work_dir=win_dir,
        )
        cmd_cf = [
            "colabfold_batch",
            "--templates",
            "--custom-template-path",
            str(templates_dir),
            "--msa-mode",
            "single_sequence",
            "--num-models",
            "1",
            "--num-recycle",
            "3",
            str(query_fasta),
            str(af2_out_dir),
        ]
        res = subprocess.run(
            cmd_cf,
            capture_output=True,
            text=True,
            env=os.environ.copy(),
            timeout=14400,
            check=False,
        )
        if res.returncode != 0:
            _dump_colabfold_diagnostics(af2_out_dir, res, query_fasta)
            sys.exit(res.returncode)
        af2_model_pdb = _locate_rank001_pdb(af2_out_dir, res, query_fasta)
        window_models.append((win, af2_model_pdb))

    stitched_pdb = Path("stitched.pdb")
    graft_report = graft_windows_onto_crystal(
        crystal_pdb=protein_pdb,
        window_models=window_models,
        report=report,
        selected_gap_keys=selected_gap_keys,
        out_pdb=stitched_pdb,
    )

    healed_pdb = Path("healed_protein.pdb")
    if healed_gaps:
        seam_report = heal_seams_openmm(
            stitched_pdb=stitched_pdb,
            target_chain_id=report.chain_id,
            healed_gaps=healed_gaps,
            out_pdb=healed_pdb,
        )
    else:
        healed_pdb.write_text(stitched_pdb.read_text(encoding="utf-8"), encoding="utf-8")
        seam_report = "OpenMM Relaxation Skipped (0 gaps selected for healing).\n"

    Path(args.out_report).write_text(graft_report + seam_report, encoding="utf-8")
    restore_complex_hetatm(
        healed_pdb=healed_pdb,
        hetatm_pdb=hetatm_pdb,
        out_pdb=Path(args.out_pdb),
    )


if __name__ == "__main__":
    main()
