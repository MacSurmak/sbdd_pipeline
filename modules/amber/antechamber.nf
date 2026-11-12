/*
 * modules/amber/antechamber.nf
 * Strictly isolated processes for small molecule parametrization (ORCA RESP and SQM AM1-BCC)
 */

process PARAMETRIZE_SUBSTANCE_BCC {
    tag "${meta.name}"
    label 'process_single'

    input:
    tuple val(meta), path(base_sdf, stageAs: 'input_base.sdf')

    output:
    tuple val(meta), path("${meta.res_name}_topology.mol2"), path("${meta.res_name}_topology.frcmod"), emit: topology

    script:
    """
    python3 ${projectDir}/workers/param/gaff2.py \\
        --sdf input_base.sdf \\
        --charge_method bcc \\
        --charge ${meta.charge} \\
        --res_name "${meta.res_name}" \\
        --forcefield "${params.param_ff}" \\
        --scfconv "${params.bcc_scfconv}" \\
        --grms_tol "${params.bcc_grms_tol}" \\
        --out_mol2 "${meta.res_name}_topology.mol2" \\
        --out_frcmod "${meta.res_name}_topology.frcmod"
    """
}
