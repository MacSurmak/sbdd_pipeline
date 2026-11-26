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
from pathlib import Path
import subprocess
import sys
from Bio import Align
from Bio.PDB import (
    Chain,
    MMCIFParser,
    Model,
    PDBIO,
    PDBParser,
    Select,
    Structure,
    Superimposer,
    is_aa,
)
from Bio.PDB.Polypeptide import protein_letters_3to1
from Bio.PDB.Residue import Residue
from colabfold.batch import convert_pdb_to_mmcif
import numpy as np
from openmm import CustomExternalForce, LangevinMiddleIntegrator
from openmm.app import ForceField, HBonds, NoCutoff, PDBFile, Simulation
from openmm.unit import (
    femtoseconds,
    kelvin,
    kilojoules_per_mole,
    nanometer,
    picoseconds,
)
from pdbfixer import PDBFixer


def _is_protein_residue(res: Residue) -> bool:
    rname = res.get_resname().strip().upper()
    if is_aa(res) and res.get_id()[0] == " ":
        return True
    return rname in ("MSE", "CSE") and "CA" in res


class ProteinOnlySelect(Select):
    def accept_residue(self, res: Residue) -> int:
        return 1 if _is_protein_residue(res) else 0


class HetatmSelect(Select):
    def accept_residue(self, res: Residue) -> int:
        return 0 if _is_protein_residue(res) else 1


def _get_pdb_sequence(chain: Chain.Chain) -> tuple[str, list[tuple[str, int, str]]]:
    modified_aa_3to1: dict[str, str] = {"MSE": "M", "CSE": "C"}
    seq: list[str] = []
    res_ids: list[tuple[str, int, str]] = []
    for res in chain:
        if _is_protein_residue(res) and "CA" in res:
            resname = res.get_resname().strip().upper()
            if resname in protein_letters_3to1:
                seq.append(protein_letters_3to1[resname])
            elif resname in modified_aa_3to1:
                seq.append(modified_aa_3to1[resname])
            else:
                raise ValueError(
                    f"FATAL: Unrecognized amino acid residue '{resname}' in structure!"
                )
            res_ids.append(res.get_id())
    return "".join(seq), res_ids


def _resolve_chain_fasta(fasta_seq: str, target_chain_id: str) -> str:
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


def detect_gaps_and_clamp(
    fasta_seq: str,
    crystal_path: Path,
    out_gaps: Path,
    out_protein: Path,
    out_hetatm: Path,
    out_clamped_fasta: Path,
) -> str:
    cryst_str = str(crystal_path).lower()
    parser_struct = (
        MMCIFParser(QUIET=True)
        if cryst_str.endswith((".cif", ".mmcif"))
        else PDBParser(QUIET=True)
    )
    st = parser_struct.get_structure("struct", str(crystal_path))

    best_chain = None
    best_len = 0
    for chain in st[0]:
        seq, _ = _get_pdb_sequence(chain)
        if len(seq) > best_len:
            best_len = len(seq)
            best_chain = chain

    if best_chain is None:
        raise ValueError(
            f"FATAL: No amino acids found in crystal structure {crystal_path}."
        )

    io = PDBIO()
    io.set_structure(best_chain.get_parent())
    io.save(str(out_protein), ProteinOnlySelect())

    io.set_structure(st[0])
    io.save(str(out_hetatm), HetatmSelect())

    clean_fasta = _resolve_chain_fasta(fasta_seq, str(best_chain.id))
    pdb_seq, pdb_res_ids = _get_pdb_sequence(best_chain)

    aligner = Align.PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2
    aligner.mismatch_score = -1
    aligner.open_gap_score = -5
    aligner.extend_gap_score = -0.5

    alignments = aligner.align(clean_fasta, pdb_seq)
    best_alignment = alignments[0]

    blocks_fasta = best_alignment.aligned[0]
    blocks_pdb = best_alignment.aligned[1]

    raw_pairs: list[dict[str, int | str]] = []
    for (f_start, f_end), (p_start, _p_end) in zip(blocks_fasta, blocks_pdb):
        for offset in range(f_end - f_start):
            f_idx = f_start + offset + 1
            p_idx = p_start + offset
            pid = pdb_res_ids[p_idx]
            raw_pairs.append(
                {
                    "fasta_resSeq": int(f_idx),
                    "crystal_hetflag": str(pid[0]),
                    "crystal_seq": int(pid[1]),
                    "crystal_icode": str(pid[2]),
                }
            )

    aligned_indices = sorted([int(p["fasta_resSeq"]) for p in raw_pairs])
    first_resolved = aligned_indices[0]
    last_resolved = aligned_indices[-1]

    clamped_seq = clean_fasta[first_resolved - 1 : last_resolved]
    clamped_offset = first_resolved - 1

    aligned_set = set(aligned_indices)
    internal_gaps: list[dict[str, int | str | bool]] = []
    in_gap = False
    gap_start = 0

    for i in range(first_resolved, last_resolved + 1):
        if i not in aligned_set:
            if not in_gap:
                in_gap = True
                gap_start = i
        elif in_gap:
            internal_gaps.append(
                {
                    "af2_start": int(gap_start - clamped_offset),
                    "af2_end": int((i - 1) - clamped_offset),
                    "orig_start": int(gap_start),
                    "orig_end": int(i - 1),
                    "sequence": str(clean_fasta[gap_start - 1 : i - 1]),
                    "is_terminal": False,
                }
            )
            in_gap = False

    clamped_superposition_pairs = [
        {
            "af2_resSeq": int(p["fasta_resSeq"]) - clamped_offset,
            "crystal_hetflag": str(p["crystal_hetflag"]),
            "crystal_seq": int(p["crystal_seq"]),
            "crystal_icode": str(p["crystal_icode"]),
        }
        for p in raw_pairs
    ]

    output_data = {
        "fasta_length": len(clamped_seq),
        "chain_id": str(best_chain.id),
        "first_resolved": first_resolved,
        "last_resolved": last_resolved,
        "internal_gaps": internal_gaps,
        "superposition_pairs": clamped_superposition_pairs,
    }

    with open(out_gaps, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2)

    with open(out_clamped_fasta, "w", encoding="utf-8") as f:
        f.write(f">clamped\n{clamped_seq}\n")

    return str(best_chain.id)


def prep_colabfold_template(
    protein_pdb: Path, fasta_path: Path, target_chain_id: str
) -> None:
    os.makedirs("custom_templates", exist_ok=True)
    with open(fasta_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if not line.startswith(">")]

    with open("query.fasta", "w", encoding="utf-8") as f:
        f.write(">tmpl\n")
        f.write("".join(lines) + "\n")

    p = PDBParser(QUIET=True)
    st = p.get_structure("tmpl", str(protein_pdb))
    if target_chain_id not in st[0]:
        raise KeyError(
            f"FATAL: Target chain '{target_chain_id}' not found in {protein_pdb} for ColabFold template!"
        )
    tmpl_st = Structure.Structure("tmpl")
    tmpl_model = Model.Model(0)
    target_chain_copy = st[0][target_chain_id].copy()
    target_chain_copy.id = "A"
    tmpl_model.add(target_chain_copy)
    tmpl_st.add(tmpl_model)

    tmpl_pdb = Path("custom_templates/tmpl.pdb")
    io = PDBIO()
    io.set_structure(tmpl_st)
    io.save(str(tmpl_pdb))
    convert_pdb_to_mmcif(tmpl_pdb)
    tmpl_pdb.unlink()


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


def graft_loops_onto_crystal(
    crystal_pdb: Path, af2_model_pdb: Path, map_json: Path, out_pdb: Path
) -> str:
    with open(map_json, "r", encoding="utf-8") as f:
        mapping = json.load(f)

    parser_pdb = PDBParser(QUIET=True)
    crystal_st = parser_pdb.get_structure("crystal", str(crystal_pdb))
    af2_st = parser_pdb.get_structure("af2", str(af2_model_pdb))

    target_chain_id = str(mapping["chain_id"])
    if target_chain_id not in crystal_st[0]:
        raise KeyError(
            f"FATAL: Target chain '{target_chain_id}' missing in {crystal_pdb}!"
        )
    c_chain = crystal_st[0][target_chain_id]
    a_chain = list(af2_st.get_chains())[0]

    af2_to_cryst = {
        int(p["af2_resSeq"]): (
            str(p["crystal_hetflag"]) if "crystal_hetflag" in p else " ",
            int(p["crystal_seq"]),
            str(p["crystal_icode"]),
        )
        for p in mapping["superposition_pairs"]
    }

    c_atoms_global = []
    a_atoms_global = []
    for pair in mapping["superposition_pairs"]:
        c_res_id = (
            str(pair["crystal_hetflag"]) if "crystal_hetflag" in pair else " ",
            int(pair["crystal_seq"]),
            str(pair["crystal_icode"]),
        )
        a_res_id = (" ", int(pair["af2_resSeq"]), " ")
        if c_res_id in c_chain and a_res_id in a_chain:
            if "CA" in c_chain[c_res_id] and "CA" in a_chain[a_res_id]:
                c_atoms_global.append(c_chain[c_res_id]["CA"])
                a_atoms_global.append(a_chain[a_res_id]["CA"])

    global_imposer = Superimposer()
    global_imposer.set_atoms(c_atoms_global, a_atoms_global)
    global_imposer.apply(af2_st.get_atoms())
    report_lines = [f"Global Baseline Core CA RMSD: {global_imposer.rms:.4f} A"]

    loop_transformed_residues: dict[int, Residue] = {}

    for g in mapping["internal_gaps"]:
        start = int(g["af2_start"])
        end = int(g["af2_end"])
        is_terminal = bool(g["is_terminal"]) if "is_terminal" in g else False

        n_stems = [
            start - offset for offset in range(1, 5) if (start - offset) in af2_to_cryst
        ]
        c_stems = [
            end + offset for offset in range(1, 5) if (end + offset) in af2_to_cryst
        ]

        has_two_sided = (len(n_stems) >= 2 and len(c_stems) >= 2) and not is_terminal
        c_stem_atoms = []
        a_stem_atoms = []

        if has_two_sided:
            for idx in n_stems + c_stems:
                c_res_id = af2_to_cryst[idx]
                a_res_id = (" ", idx, " ")
                if c_res_id in c_chain and a_res_id in a_chain:
                    for aname in ("N", "CA", "C"):
                        if aname in c_chain[c_res_id] and aname in a_chain[a_res_id]:
                            c_stem_atoms.append(c_chain[c_res_id][aname])
                            a_stem_atoms.append(a_chain[a_res_id][aname])

        if has_two_sided and len(c_stem_atoms) >= 12:
            local_imposer = Superimposer()
            local_imposer.set_atoms(c_stem_atoms, a_stem_atoms)
            rotran = local_imposer.rotran
            if rotran is None:
                raise RuntimeError(
                    f"FATAL: Superimposer failed to compute rotran for loop [{start}-{end}]!"
                )
            for r_idx in range(start, end + 1):
                a_res_id = (" ", r_idx, " ")
                if a_res_id in a_chain:
                    res_copy = a_chain[a_res_id].copy()
                    if not isinstance(res_copy, Residue):
                        raise TypeError(
                            f"FATAL: Expected Biopython Residue copy at index {r_idx}, got {type(res_copy).__name__}!"
                        )
                    for atom in res_copy:
                        atom.coord = np.dot(atom.coord, rotran[0]) + rotran[1]
                    loop_transformed_residues[r_idx] = res_copy
            report_lines.append(
                f"Loop [{start}-{end}]: Grafted with local stem RMSD {local_imposer.rms:.4f} A"
            )
        else:
            for r_idx in range(start, end + 1):
                a_res_id = (" ", r_idx, " ")
                if a_res_id in a_chain:
                    res_copy = a_chain[a_res_id].copy()
                    if not isinstance(res_copy, Residue):
                        raise TypeError(
                            f"FATAL: Expected Biopython Residue copy at index {r_idx}, got {type(res_copy).__name__}!"
                        )
                    loop_transformed_residues[r_idx] = res_copy
            report_lines.append(
                f"Region [{start}-{end}]: Terminal overhang preserved globally."
            )

    hybrid_st = Structure.Structure("hybrid")
    hybrid_model = Model.Model(0)
    target_chain_id = str(mapping["chain_id"]) if "chain_id" in mapping else str(c_chain.id)
    hybrid_chain = Chain.Chain(target_chain_id)
    hybrid_model.add(hybrid_chain)
    hybrid_st.add(hybrid_model)

    for i in range(1, int(mapping["fasta_length"]) + 1):
        if i in loop_transformed_residues:
            res = loop_transformed_residues[i]
            res.id = (" ", i, " ")
            hybrid_chain.add(res)
        elif i in af2_to_cryst:
            c_res_id = af2_to_cryst[i]
            if c_res_id in c_chain:
                res = _canonicalize_modified_residue(c_chain[c_res_id].copy())
                res.id = (" ", i, " ")
                hybrid_chain.add(res)

    for other_chain in crystal_st[0]:
        if other_chain.id != target_chain_id:
            chain_copy = Chain.Chain(other_chain.id)
            for orig_res in other_chain:
                res_copy = _canonicalize_modified_residue(orig_res.copy())
                if orig_res.get_resname().strip().upper() in ("MSE", "CSE"):
                    res_copy.id = (" ", orig_res.get_id()[1], orig_res.get_id()[2])
                chain_copy.add(res_copy)
            hybrid_model.add(chain_copy)

    io = PDBIO()
    io.set_structure(hybrid_st)
    io.save(str(out_pdb))
    return "\n".join(report_lines) + "\n"


def heal_seams_openmm(stitched_pdb: Path, map_json: Path, out_pdb: Path) -> str:
    with open(map_json, "r", encoding="utf-8") as f:
        mapping = json.load(f)

    relax_residues: set[int] = set()
    for g in mapping["internal_gaps"]:
        start_relax = int(g["af2_start"]) - 2
        end_relax = int(g["af2_end"]) + 2
        for i in range(start_relax, end_relax + 1):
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
    force.addGlobalParameter("k", 10000.0 * kilojoules_per_mole / nanometer**2)
    force.addPerParticleParameter("x0")
    force.addPerParticleParameter("y0")
    force.addPerParticleParameter("z0")

    target_chain_id = str(mapping["chain_id"])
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

    integrator = LangevinMiddleIntegrator(
        300 * kelvin, 1 / picoseconds, 2 * femtoseconds
    )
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
    parser.add_argument("--out_pdb", default="final_complex.pdb")
    parser.add_argument("--out_report", default="healing_report.txt")
    args = parser.parse_args()

    gaps_json = Path("gaps.json")
    protein_pdb = Path("protein_only.pdb")
    hetatm_pdb = Path("hetatm_only.pdb")
    clamped_fasta = Path("clamped_sequence.fasta")

    target_chain_id = detect_gaps_and_clamp(
        fasta_seq=str(args.fasta_seq),
        crystal_path=Path(args.crystal).resolve(),
        out_gaps=gaps_json,
        out_protein=protein_pdb,
        out_hetatm=hetatm_pdb,
        out_clamped_fasta=clamped_fasta,
    )

    prep_colabfold_template(
        protein_pdb=protein_pdb,
        fasta_path=clamped_fasta,
        target_chain_id=target_chain_id,
    )

    cmd_cf = [
        "colabfold_batch",
        "--templates",
        "--custom-template-path",
        "custom_templates",
        "--msa-mode",
        "single_sequence",
        "--num-models",
        "1",
        "--num-recycle",
        "3",
        "query.fasta",
        "af2_output",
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
        print(
            f"FATAL: ColabFold prediction failed (exit {res.returncode}):\n"
            f"{res.stdout}\n{res.stderr}",
            file=sys.stderr,
        )
        sys.exit(res.returncode)

    af2_model_pdb = _locate_rank001_pdb(Path("af2_output"), res, clamped_fasta)

    stitched_pdb = Path("stitched.pdb")
    graft_report = graft_loops_onto_crystal(
        crystal_pdb=protein_pdb,
        af2_model_pdb=af2_model_pdb,
        map_json=gaps_json,
        out_pdb=stitched_pdb,
    )

    healed_pdb = Path("healed_protein.pdb")
    seam_report = heal_seams_openmm(
        stitched_pdb=stitched_pdb,
        map_json=gaps_json,
        out_pdb=healed_pdb,
    )

    Path(args.out_report).write_text(graft_report + seam_report, encoding="utf-8")

    restore_complex_hetatm(
        healed_pdb=healed_pdb,
        hetatm_pdb=hetatm_pdb,
        out_pdb=Path(args.out_pdb),
    )


if __name__ == "__main__":
    main()
