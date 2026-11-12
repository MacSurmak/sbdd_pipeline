/*
 * modules/schrodinger/glide_dock.nf
 * Glide Docking Module
 */

process GLIDE_DOCK {
    tag "${meta.id}"
    label 'process_medium'

    input:
    tuple val(meta), path(grid_zip), path(ligands_mae)
    val(precision)
    val(poses_per_lig)
    val(forcefield)
    val(epik_penalties)
    val(postdock)
    val(lig_vscale)
    val(lig_ccut)

    output:
    tuple val(meta), path("glide_dock_pv.maegz"), emit: pv_maegz, optional: true
    tuple val(meta), path("glide_dock.csv"), emit: scores_csv, optional: true
    tuple val(meta), path("glide_dock.sdf"), emit: poses_sdf, optional: true

    script:
    """
    schrodinger run python3 ${projectDir}/workers/schrodinger/glide.py glide_dock \\
        --grid_zip ${grid_zip} \\
        --ligands_mae ${ligands_mae} \\
        --precision ${precision} \\
        --poses_per_lig ${poses_per_lig} \\
        --forcefield ${forcefield} \\
        --epik_penalties "${epik_penalties}" \\
        --postdock "${postdock}" \\
        --lig_vscale ${lig_vscale} \\
        --lig_ccut ${lig_ccut} \\
        --out_pv glide_dock_pv.maegz \\
        --out_csv glide_dock.csv \\
        --out_sdf glide_dock.sdf
    """
}

