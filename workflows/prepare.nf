/*
 * workflows/prepare.nf
 * Standalone receptor and ligand preparation workflow with ensemble support
 */

include { PREPARE_RECEPTOR } from '../subworkflows/prepare_receptor'
include { PREPARE_LIGANDS  } from '../subworkflows/prepare_ligands'

workflow PREPARE_WF {
    if (!params.plan) { error "FATAL: Parameter --plan (JSON) is required for database-driven preparation." }
    
    def planFile = file(params.plan)
    if (!planFile.exists()) { error "FATAL: Plan file not found at ${params.plan}" }
    
    def planData = new groovy.json.JsonSlurperClassic().parseText(planFile.text)

    // 1. Process Receptors if present in plan
    def receptorList = planData.receptors ?: (planData instanceof List ? planData : [])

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
                spec_json: target.spec_json
            ]
            
            [ meta, rec_path.toAbsolutePath() ]
        }

        PREPARE_RECEPTOR(
            ch_targets,
            params.membrane,
            params.membrane_type,
            params.membrane_topo,
            params.membrane_chains,
            params.target_ph,
            params.ph_tolerance,
            params.minimize_rmsd,
            params.cap_termini
        )
    }

    // 2. Process Ligands in pre-planned batches if present in plan
    def batchList = planData.ligprep_batches ?: []
    if (batchList) {
        if (!params.batch_size || !params.ligand_ph || !params.ligand_ph_tol || !params.ligprep_ff || !params.max_states) {
            error "FATAL: Ligand preparation parameters missing in configuration! Check glide.yaml and gnina.yaml."
        }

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

        PREPARE_LIGANDS(
            ch_lig_batches,
            params.ligand_ph,
            params.ligand_ph_tol,
            params.ligprep_ff,
            params.max_states,
            params.outdir
        )

        PREPARE_LIGANDS.out.receipt.collectFile(
            name: 'prep_ligand_receipt.tsv',
            storeDir: params.outdir,
            keepHeader: false
        )
    }
}
