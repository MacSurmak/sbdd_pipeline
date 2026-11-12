/*
 * modules/membrane/immers.nf
 * PPM 3.0 Standalone Membrane Immersion Calculation
 * Self-contained worker process: zero external script file staging.
 */

process IMMERS {
    tag "${meta.id}"
    label "process_medium"

    input:
    tuple val(meta), path(pure_protein_pdb)
    val(membrane_type)
    val(membrane_topo)
    val(membrane_chains)

    output:
    tuple val(meta), path("${meta.id}_oriented.pdb"), emit: oriented_pdb
    tuple val(meta), path("${meta.id}_membrane.json"), emit: membrane_json
    tuple val(meta), path("${meta.id}_membrane.txt"), emit: membrane_txt

    script:
    """
    python3 ${projectDir}/workers/membrane/ppm_immers.py \\
        --pdb ${pure_protein_pdb} \\
        --membrane_type ${membrane_type} \\
        --membrane_topo ${membrane_topo} \\
        --membrane_chains ${membrane_chains} \\
        --out_id ${meta.id}
    """
}
