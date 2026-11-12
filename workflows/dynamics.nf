/*
 * workflows/dynamics.nf
 * Standalone MD system setup, chunked simulation, and trajectory analysis
 */

include { RUN_CHUNKED_MD   } from '../subworkflows/run_chunked_md'

workflow DYNAMICS_WF {
    if (!params.md_plan) { error "FATAL: Parameter --md_plan must be provided for dynamics." }

    def planFile = file(params.md_plan)
    def planData = new groovy.json.JsonSlurperClassic().parseText(planFile.text)
    def cfg = planData.config
    def systemsList = planData.systems

    ch_systems_to_simulate = Channel.fromList(systemsList).map { target ->
        def meta = [
            id: target.id,
            project: params.project_name,
            replicates: target.reps_to_run
        ]
        def gro = file(target.gro).toAbsolutePath()
        def top = file(target.top).toAbsolutePath()
        def ndx = file(target.ndx).toAbsolutePath()
        def posre_files = target.posre_files.collect { file(it).toAbsolutePath() }

        [ meta, gro, top, ndx, posre_files ]
    }

    ch_md_protocol = Channel.fromPath("${cfg.md_protocol}/*", checkIfExists: true).collect()

    RUN_CHUNKED_MD(
        ch_systems_to_simulate,
        ch_md_protocol,
        cfg
    )
}
