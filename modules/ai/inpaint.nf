/*
 * modules/ai/inpaint.nf
 * Monolithic GPU Worker Process for Loop Healing
 * Runs Detect Gaps -> ColabFold -> Graft -> OpenMM -> Restore HETATM in a single container invocation
 */

process HEAL_STRUCTURE {
    tag "${meta.id}"

    input:
    tuple val(meta), path(raw_pdb)

    output:
    tuple val(meta), path("final_complex.pdb"), emit: healed_pdb
    path("healing_report.txt"), emit: report

    script:
    """
    colabfold_python ${projectDir}/workers/heal/loop_inpaint.py \\
        --crystal ${raw_pdb} \\
        --fasta_seq "${meta.fasta_seq}" \\
        --heal_gaps '${meta.heal_gaps_json}' \\
        --out_pdb final_complex.pdb \\
        --out_report healing_report.txt
    """
}
