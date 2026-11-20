/*
 * modules/schrodinger/prepwizard.nf
 * Protein Preparation Wizard
 */

process PREPWIZARD {
    tag "${meta.id}"

    input:
    tuple val(meta), path(complex_mae), path(poses_spec_json), path(state_sdfs, stageAs: 'state_sdfs_?/*')
    val(target_ph)
    val(min_rmsd)
    val(cap_termini)

    output:
    tuple val(meta), path("receptor.mae"), emit: prepared_mae

    script:
    def cap_flag = (cap_termini.toString() == 'true') ? "--cap_termini" : ""
    def states_arg = (state_sdfs && state_sdfs.size() > 0) ? "--state_sdfs ${state_sdfs}" : ""
    """
    schrodinger run python3 ${projectDir}/workers/schrodinger/prepwizard.py extract_heterogens \\
        --complex_mae ${complex_mae} \\
        --poses_spec_json ${poses_spec_json} \\
        --out_dir raw_heterogens

    python3 ${projectDir}/workers/amber/transfer_heterogens.py \\
        --poses_spec_json ${poses_spec_json} \\
        --raw_dir raw_heterogens \\
        --out_dir mapped_heterogens \\
        ${states_arg}

    schrodinger run python3 ${projectDir}/workers/schrodinger/prepwizard.py prepwizard \\
        --complex_mae ${complex_mae} \\
        --poses_spec_json ${poses_spec_json} \\
        --mapped_dir mapped_heterogens \\
        --out_mae receptor.mae \\
        --target_ph ${target_ph} \\
        --min_rmsd ${min_rmsd} \\
        ${cap_flag}
    """
}

