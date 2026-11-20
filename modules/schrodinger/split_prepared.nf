/*
 * modules/schrodinger/split_prepared.nf
 * Splits fully prepared/protonated complex into separate receptor and ligand files.
 */

process SPLIT_PREPARED {
    tag "${meta.id}"

    input:
    tuple val(meta), path(complex_prepared_mae), path(poses_spec_json)

    output:
    tuple val(meta), path("${meta.name}_receptor.mae"), emit: prepared_mae
    tuple val(meta), path("${meta.name}_receptor.pdb"), emit: prepared_pdb
    tuple val(meta), path("${meta.name}_holo_pv.maegz"), emit: holo_pv, optional: true
    path("substances/**"), emit: published_poses, optional: true
    path("prep_poses_receipt.tsv"), emit: poses_receipt, optional: true
    path("extracted_poses.json"), emit: poses_manifest

    script:
    """
    schrodinger run python3 ${projectDir}/workers/schrodinger/prepwizard.py split_prepared \\
        --complex_mae ${complex_prepared_mae} \\
        --poses_spec_json ${poses_spec_json} \\
        --out_receptor_mae "${meta.name}_receptor.mae" \\
        --out_receptor_pdb "${meta.name}_receptor.pdb" \\
        --out_holo_pv "${meta.name}_holo_pv.maegz" \\
        --out_manifest extracted_poses.json \\
        --out_receipt prep_poses_receipt.tsv
    """
}
