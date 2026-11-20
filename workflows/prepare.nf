/*
 * workflows/prepare.nf
 * Standalone receptor and ligand preparation workflow with ensemble support
 */

include { EPIK_SUBSTANCE   } from '../modules/schrodinger/epik_states'
include { PREPARE_RECEPTOR } from '../subworkflows/prepare_receptor'
include { PREPARE_LIGANDS  } from '../subworkflows/prepare_ligands'

workflow PREPARE_WF {
    if (params.states_plan) {
        def sPlanFile = file(params.states_plan)
        if (!sPlanFile.exists()) { error "FATAL: States plan file not found at ${params.states_plan}" }
        def sPlanData = new groovy.json.JsonSlurperClassic().parseText(sPlanFile.text)
        def sCfg = sPlanData.config
        def sItems = sPlanData.substances ?: []

        ch_epik_in = Channel.fromList(sItems).map { item ->
            def spec_f = file(item.spec_json)
            if (!spec_f.exists()) { error "FATAL: Substance Epik spec JSON not found: ${item.spec_json}" }
            def meta = [
                id: item.res_name,
                inchikey: item.inchikey,
                project: params.project_name
            ]
            [ meta, spec_f.toAbsolutePath() ]
        }

        EPIK_SUBSTANCE(
            ch_epik_in,
            sCfg.target_ph,
            sCfg.ph_tolerance,
            sCfg.epik_max_states,
            params.outdir
        )

        EPIK_SUBSTANCE.out.receipt.collectFile(
            name: 'prep_states_receipt.tsv',
            storeDir: params.outdir,
            keepHeader: false
        )
    } else if (params.plan) {
        def planFile = file(params.plan)
        if (!planFile.exists()) { error "FATAL: Plan file not found at ${params.plan}" }

        def planData = new groovy.json.JsonSlurperClassic().parseText(planFile.text)
        def cfg = planData.config

        // 1. Process Receptors if present in plan
        def receptorList = planData.receptors ?: []

        if (receptorList) {
            ch_targets = Channel.fromList(receptorList).map { target ->
                def rec_path = file(target.path)
                if (!rec_path.exists()) {
                    error "FATAL: Path explicitly provided by DB does not exist: ${target.path}"
                }

                def meta = [
                    id: target.name,
                    name: target.name,
                    target: target.target_name,
                    prep_mode: target.prep_mode,
                    project: params.project_name,
                    native_ligand: target.native_ligand ?: "",
                    cofactors: target.cofactors ?: [],
                    heterogens: target.heterogens ?: [],
                    state_sdfs: target.state_sdfs ?: [],
                    spec_json: target.spec_json
                ]

                [ meta, rec_path.toAbsolutePath() ]
            }

            PREPARE_RECEPTOR(ch_targets, cfg)
        }

        // 2. Process Ligands in pre-planned batches if present in plan
        def batchList = planData.ligprep_batches ?: []
        if (batchList) {
            ch_lig_batches = Channel.fromList(batchList).map { batch_entry ->
                def sdf_files = batch_entry.sdfs.collect { sdf_p ->
                    def lig_path = file(sdf_p)
                    if (!lig_path.exists()) {
                        error "FATAL: Ligand file path does not exist: ${sdf_p}"
                    }
                    lig_path.toAbsolutePath()
                }
                def spec_json = file(batch_entry.spec_json).toAbsolutePath()
                def meta = [
                    id: "b${batch_entry.batch_idx}",
                    batch_idx: batch_entry.batch_idx,
                    project: params.project_name
                ]
                [ meta, spec_json, sdf_files ]
            }

            PREPARE_LIGANDS(ch_lig_batches, cfg, params.outdir)

            PREPARE_LIGANDS.out.receipt.collectFile(
                name: 'prep_ligand_receipt.tsv',
                storeDir: params.outdir,
                keepHeader: false
            )
        }
    } else {
        error "FATAL: Parameter --plan (JSON) or --states_plan (JSON) is required for database-driven preparation."
    }
}
