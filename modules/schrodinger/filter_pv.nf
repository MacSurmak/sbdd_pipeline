/*
 * modules/schrodinger/filter_pv.nf
 * Filters Pose Viewer file based on funnel whitelist CSV for a specific frame,
 * splitting into chunked PV files for massive distributed Prime MM-GBSA execution.
 * Self-contained worker process: zero external script file staging.
 */

process FILTER_PV {
    tag "${meta.id}"

    input:
    tuple val(meta), path(poses_file), path(receptor_mae)
    path(whitelist_csv)
    val(batch_size)

    output:
    tuple val(meta), path("${meta.id}_filtered_pv.maegz"), emit: filtered_pv, optional: true
    tuple val(meta), path("${meta.id}_filtered_c*.maegz"), emit: filtered_pv_chunks, optional: true

    script:
    def frame_id = meta.frame_name ?: meta.id
    def rec_arg = (receptor_mae && receptor_mae.name != 'NO_RECEPTOR') ? "--receptor ${receptor_mae}" : ""
    def wl_arg = (whitelist_csv && whitelist_csv.name != 'NO_WHITELIST') ? "--whitelist ${whitelist_csv}" : ""
    """
    schrodinger run python3 ${projectDir}/workers/schrodinger/prime_mmgbsa.py filter_pv \\
        --input ${poses_file} \\
        ${rec_arg} \\
        --output ${meta.id}_filtered_pv.maegz \\
        --out_prefix ${meta.id}_filtered \\
        ${wl_arg} \\
        --frame "${frame_id}" \\
        --batch_size ${batch_size} \\
        --max_poses 1
    """
}
