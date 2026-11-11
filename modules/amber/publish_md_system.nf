/*
 * modules/amber/publish_md_system.nf
 * Publishes validated MD system topologies and generates dry GROMACS topology for MM-PBSA
 */

process PUBLISH_MD_SYSTEM {
    tag "${meta.id}"
    label 'process_single'
    publishDir path: { "${params.outdir}/systems/${meta.id}/md_topology" }, mode: 'copy'

    input:
    tuple val(meta), path(gro), path(top), path(ndx), path(posre), path(dry_prmtop)

    output:
    tuple val(meta), path("${meta.id}_step3.gro"), path("${meta.id}_topol.top"), path("${meta.id}_index.ndx"), path("posre_*.itp", includeInputs: true), path("${meta.id}_complex_dry.prmtop"), path("${meta.id}_complex_dry.top")

    script:
    """
    cp -L "${gro}" "${meta.id}_step3.gro"
    cp -L "${top}" "${meta.id}_topol.top"
    cp -L "${ndx}" "${meta.id}_index.ndx"
    cp -L "${dry_prmtop}" "${meta.id}_complex_dry.prmtop"
    python3 ${projectDir}/bin/convert_amber_to_gmx.py \\
        --prmtop "${dry_prmtop}" \\
        --out_top "${meta.id}_complex_dry.top"
    """
}
