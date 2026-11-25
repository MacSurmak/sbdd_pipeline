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
            maxwarn: (target.maxwarn as int)
        ]
        def gro = file(target.gro).toAbsolutePath()
        def top = file(target.top).toAbsolutePath()
        def ndx = file(target.ndx).toAbsolutePath()
        def posre_files = target.posre_files.collect { file(it).toAbsolutePath() }

        [ meta, target.reps_to_run, gro, top, ndx, posre_files ]
    }

    ch_eq_protocol = Channel.fromPath("${cfg.md_protocol}/*", checkIfExists: true)
        .filter { it.name != 'prod.mdp' }
        .toSortedList { a, b -> a.name <=> b.name }
    ch_prod_protocol = Channel.value(file("${cfg.md_protocol}/prod.mdp", checkIfExists: true))

    RUN_CHUNKED_MD(
        ch_systems_to_simulate,
        ch_eq_protocol,
        ch_prod_protocol,
        cfg
    )

    RUN_CHUNKED_MD.out.grompp_audit.collectFile(name: 'grompp_audit.jsonl', storeDir: params.outdir)

    RUN_CHUNKED_MD.out.final_state.map { meta, out_gro, out_cpt, out_tpr, top, ndx, pos ->
        def raw_dir = file("${params.outdir}/md_runs/${meta.id}/rep_${meta.rep}/raw").toAbsolutePath()
        "${meta.id}\t${meta.rep}\t${raw_dir}\t${raw_dir}/sys_ref.tpr\t${raw_dir}/md_1.xtc"
    }.collectFile(name: 'dynamics_receipt.tsv', storeDir: params.outdir, newLine: true)
}
