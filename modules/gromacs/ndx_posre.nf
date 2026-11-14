/*
 * modules/gromacs/ndx_posre.nf
 * Generates GROMACS index.ndx, thermostat groups PROT_LIG/SOL_ION, and multi-level position restraints
 */

process NDX_POSRE {
    tag "${meta.id}"

    input:
    tuple val(meta), path(input_gro), path(topol_top), path(dry_prmtop)
    val(restraints_fc)

    output:
    tuple val(meta), path("index.ndx"), path("topol.top"), path("posre_*.itp"), emit: restraints

    script:
    def prod_fc = meta.prod_restraints_fc ?: 0
    def prod_grp = meta.prod_restraints_group ?: "C-alpha"
    def prod_fc_arg = (prod_fc.toString().toInteger() > 0) ? "--prod_fc ${prod_fc}" : ""
    def prod_grp_arg = (prod_fc.toString().toInteger() > 0) ? "--prod_group \"${prod_grp}\"" : ""
    """
    python3 ${projectDir}/workers/gromacs/ndx_posre.py \\
        --input_gro ${input_gro} \\
        --topol ${topol_top} \\
        --dry_prmtop ${dry_prmtop} \\
        --forces "${restraints_fc}" \\
        ${prod_fc_arg} \\
        ${prod_grp_arg}
    """
}
