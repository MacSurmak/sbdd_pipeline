/*
 * modules/amber/merge_pdb.nf
 * Cleanly merges protein and ligand PDB files using native bash utilities.
 */

process MERGE_PDB {
    tag "${meta.id}"

    input:
    tuple val(meta), path(rec_pdb), path(lig_sdf), path(lig_tmpl_sdf, stageAs: 'lig_tmpl/*'), path(ion_sdfs, stageAs: 'ion_sdfs_?/*'), path(cofactor_sdfs, stageAs: 'cof_sdfs_?/*'), path(cofactor_tmpl_sdfs, stageAs: 'cof_tmpl_?/*')
    val(ss_cutoff)

    output:
    tuple val(meta), path("complex_dry.pdb"), emit: complex_pdb

    script:
    def lig_arg = (lig_sdf && lig_sdf.name != 'NO_FILE') ? "--lig_sdf ${lig_sdf} --lig_resname \"${meta.lig_resname}\"" : ""
    def lig_tmpl_arg = (lig_tmpl_sdf && lig_tmpl_sdf.name != 'NO_FILE') ? "--lig_template_sdf ${lig_tmpl_sdf}" : ""
    def ion_sdfs_arg = (ion_sdfs && ion_sdfs.size() > 0) ? "--ion_sdfs ${ion_sdfs}" : ""
    def ion_res_arg = (meta.ion_resnames && meta.ion_resnames.size() > 0) ? "--ion_resnames ${meta.ion_resnames.collect { "\"${it}\"" }.join(' ')}" : ""
    def cof_sdfs_arg = (cofactor_sdfs && cofactor_sdfs.size() > 0) ? "--cofactor_sdfs ${cofactor_sdfs}" : ""
    def cof_tmpl_arg = (cofactor_tmpl_sdfs && cofactor_tmpl_sdfs.size() > 0) ? "--cofactor_template_sdfs ${cofactor_tmpl_sdfs}" : ""
    def cof_res_arg = (meta.cofactor_resnames && meta.cofactor_resnames.size() > 0) ? "--cofactor_resnames ${meta.cofactor_resnames.collect { "\"${it}\"" }.join(' ')}" : ""
    """
    python3 ${projectDir}/workers/amber/complex_assembler.py \\
        --rec_pdb ${rec_pdb} \\
        --ss_cutoff ${ss_cutoff} \\
        --out_pdb complex_dry.pdb \\
        ${lig_arg} \\
        ${lig_tmpl_arg} \\
        ${ion_sdfs_arg} \\
        ${ion_res_arg} \\
        ${cof_sdfs_arg} \\
        ${cof_tmpl_arg} \\
        ${cof_res_arg}
    """
}
