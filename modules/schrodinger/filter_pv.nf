/*
 * modules/schrodinger/filter_pv.nf
 * Filters Pose Viewer file based on funnel whitelist CSV for a specific frame,
 * splitting into chunked PV files for massive distributed Prime MM-GBSA execution.
 * Self-contained worker process: zero external script file staging.
 */

process FILTER_PV {
    tag "${meta.id}"

    input:
    tuple val(meta), path(spec_json)

    output:
    tuple val(meta), path("${meta.id}_filtered_pv.maegz"), emit: filtered_pv, optional: true
    tuple val(meta), path("${meta.id}_filtered_c*.maegz"), emit: filtered_pv_chunks

    script:
    """
    schrodinger run python3 ${projectDir}/workers/schrodinger/prime_mmgbsa.py filter_pv \\
        --spec_json ${spec_json} \\
        --output ${meta.id}_filtered_pv.maegz \\
        --out_prefix ${meta.id}_filtered
    """
}
