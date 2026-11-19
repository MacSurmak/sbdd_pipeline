/*
 * modules/reporting/summarize.nf
 * Aggregates all raw docking, MM-GBSA, and GNINA metrics into consensus ranking CSV tables
 */

process SUMMARIZE_DOCKING {
    tag "${project_name}"

    input:
    val(project_name)
    path(plan_json)
    path(summary_files, stageAs: 'in_files/*')
    val(native_ligand)
    val(benchmark_ligands)

    output:
    path("ranking.csv"), emit: ranking_csv
    path("docking_combined_raw.csv"), emit: raw_csv
    path("cross_frame_matrix.csv"), emit: matrix_csv
    path("summary.json"), emit: summary_json

    script:
    def nat_arg = native_ligand ? "--native_ligand \"${native_ligand}\"" : ""
    def bench_arg = benchmark_ligands ? "--benchmark_ligands ${benchmark_ligands.tokenize(' ').collect { "\"${it}\"" }.join(' ')}" : ""
    """
    python3 ${projectDir}/workers/docking/summarize.py \\
        --mode summarize \\
        --plan ${plan_json} \\
        --docking_dir in_files \\
        ${nat_arg} \\
        ${bench_arg} \\
        --outdir .
    """
}
