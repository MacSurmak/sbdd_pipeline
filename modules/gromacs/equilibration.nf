/*
 * modules/gromacs/equilibration.nf
 * Executes multi-stage energy minimization and equilibration (NVT/NPT) on Slurm GPU
 */

process GMX_EQUILIBRATION {
    tag "${meta.id}"

    input:
    tuple val(meta), path(input_gro), path(topol_top), path(index_ndx), path(posre_files)
    path md_protocol
    val minim_flags
    val eq_flags

    output:
    tuple val(meta), path("eq_final.gro"), path("eq_final.cpt"), path("eq_final.tpr"), emit: equilibrated_state
    tuple val(meta), path("*.log"), emit: logs
    path("grompp_audit.jsonl"), emit: grompp_audit

    script:
    """
    python3 ${projectDir}/workers/gromacs/equilibrate.py \\
        --input_gro ${input_gro} \\
        --topol ${topol_top} \\
        --ndx ${index_ndx} \\
        --cpus ${task.cpus} \\
        --posre_files posre_*.itp \\
        --sys_name "${meta.id}" \\
        --minim_flags "${minim_flags}" \\
        --eq_flags "${eq_flags}" \\
        --maxwarn ${meta.maxwarn}
    """
}
