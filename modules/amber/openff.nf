/*
 * modules/amber/openff.nf
 * Builds OpenFF Sage topology (mol2 + frcmod) with guaranteed ahead-of-time disjoint namespaces
 */

process PARAMETRIZE_SUBSTANCE_OPENFF {
    tag "${meta.name}"

    input:
    tuple val(meta), path(base_sdf), path(charges_crg)

    output:
    tuple val(meta), path("${meta.res_name}_topology.mol2"), path("${meta.res_name}_topology.frcmod"), emit: topology

    script:
    def charges_arg = (charges_crg && charges_crg.name != 'NO_CHARGES') ? "--charges ${charges_crg}" : ""
    def ff_file = meta.forcefield.endsWith('.offxml') ? meta.forcefield : "${meta.forcefield}.offxml"
    def worker_md5 = file("${projectDir}/workers/param/openff_param.py").text.md5()
    """
    # openff_param_md5=${worker_md5}
    export HOME="${params.outdir}"
    export XDG_CACHE_HOME="${params.outdir}/.cache"
    mkdir -p "${params.outdir}/.cache/OPENFF_NAGL_MODELS"
    python3 ${projectDir}/workers/param/openff_param.py \\
        --sdf ${base_sdf} \\
        --charge ${meta.charge} \\
        --res_name "${meta.res_name}" \\
        --forcefield "${ff_file}" \\
        --charge_method "${meta.method}" \\
        ${charges_arg} \\
        --prefix "${meta.atom_type_prefix}" \\
        --out_mol2 "${meta.res_name}_topology.mol2" \\
        --out_frcmod "${meta.res_name}_topology.frcmod"
    """
}
