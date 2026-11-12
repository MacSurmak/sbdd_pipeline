/*
 * workflows/rescore.nf
 * Standalone Prime MM-GBSA and Consensus Rescoring Workflow
 */

include { FILTER_PV }      from '../modules/schrodinger/filter_pv'
include { PRIME_MMGBSA }   from '../modules/schrodinger/prime_mmgbsa'
include { MERGE_CSV }      from '../modules/common/helpers'

workflow RESCORE_WF {
    if (!params.rescore_plan) {
        error "FATAL: Parameter --rescore_plan (JSON) is required."
    }

    def planFile = file(params.rescore_plan)
    if (!planFile.exists()) {
        error "FATAL: Rescore plan file not found: ${params.rescore_plan}"
    }

    def planData = new groovy.json.JsonSlurperClassic().parseText(planFile.text)
    def cfg = planData.config
    def prime_job = cfg.job_type
    def mem_enabled = cfg.membrane
    def run_name = planData.dock_run_name

    ch_tasks = Channel.fromList(planData.tasks).map { task ->
        def spec_f = file(task.spec_json)
        if (!spec_f.exists()) {
            error "FATAL: Frame rescore specification JSON not found: ${task.spec_json}"
        }
        def meta = [
            id: task.name,
            frame_id: task.name,
            run_name: run_name,
            project: params.project_name
        ]
        [ meta, spec_f.toAbsolutePath() ]
    }

    // 1. Package selected 3NF poses and holo receptor into balanced Pose Viewer chunks
    FILTER_PV(ch_tasks)

    ch_mmgbsa_in = FILTER_PV.out.filtered_pv_chunks.flatMap { meta, files ->
        def fileList = files instanceof List ? files : [files]
        fileList.sort { it.name }.withIndex().collect { f, idx ->
            def chunk_meta = [
                id: "${meta.id}_mmc${idx}",
                frame_id: meta.frame_id,
                run_name: meta.run_name,
                chunk_idx: idx,
                project: meta.project
            ]
            [ chunk_meta, f ]
        }
    }

    // 2. Distributed Prime MM-GBSA evaluation across Slurm nodes
    PRIME_MMGBSA(ch_mmgbsa_in, prime_job, mem_enabled)

    // 3. Merge chunk CSVs per receptor frame
    ch_to_merge = PRIME_MMGBSA.out.scores_csv.map { chunk_meta, csv ->
        def frame_meta = [
            id: chunk_meta.frame_id,
            frame_id: chunk_meta.frame_id,
            run_name: chunk_meta.run_name,
            project: chunk_meta.project
        ]
        [ frame_meta, csv ]
    }.groupTuple(by: 0, sort: true)

    MERGE_CSV(ch_to_merge)

    // 4. Emit deterministic TSV receipt mapping frame_id to merged CSV deliverable
    ch_receipt_entries = MERGE_CSV.out.merged_csv.map { meta, csv ->
        def pub_csv = "${params.outdir}/docking/${meta.run_name}/${meta.frame_id}/merged.csv"
        "${meta.frame_id}\t${pub_csv}"
    }
    ch_receipt_entries.collectFile(name: 'rescore_receipt.tsv', storeDir: params.outdir, newLine: true)
}
