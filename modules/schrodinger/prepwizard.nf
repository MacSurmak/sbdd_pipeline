/*
 * modules/schrodinger/prepwizard.nf
 * Protein Preparation Wizard
 */

process PREPWIZARD {
    tag "${meta.id}"

    input:
    tuple val(meta), path(complex_mae), path(poses_spec_json)
    val(target_ph)
    val(ph_tolerance)
    val(min_rmsd)
    val(cap_termini)

    output:
    tuple val(meta), path("receptor.mae"), emit: prepared_mae

    script:
    def cap_flag = (cap_termini.toString() == 'true') ? "--cap_termini" : ""
    """
    schrodinger run python3 ${projectDir}/workers/schrodinger/prepwizard.py prepwizard \\
        --complex_mae ${complex_mae} \\
        --poses_spec_json ${poses_spec_json} \\
        --out_mae receptor.mae \\
        --target_ph ${target_ph} \\
        --ph_tolerance ${ph_tolerance} \\
        --min_rmsd ${min_rmsd} \\
        ${cap_flag}
    """
}

