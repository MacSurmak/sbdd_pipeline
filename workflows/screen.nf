/*
 * workflows/screen.nf
 * Decoupled parallel docking workflow.
 * Consumes pre-prepared receptors and pre-prepared ligands directly from DB plan.
 */

include { DOCK_LIBRARY          } from "../subworkflows/dock_library"
include { SUMMARIZE_DOCKING     } from "../modules/reporting/summarize"
include { BATCH_UNIDOCK_LIGANDS; BATCH_GLIDE_LIGANDS } from "../modules/common/helpers"

workflow SCREEN_WF {
    if (!params.dock_plan) { error "FATAL: Parameter --dock_plan (JSON) is required." }

    def planFile = file(params.dock_plan)
    def planData = new groovy.json.JsonSlurperClassic().parseText(planFile.text)
    def cfg = planData.config

    // 1. Receptors
    ch_targets = Channel.fromList(planData.receptors).map { rec ->
        def target_id = rec.name
        def rec_mae = file(rec.path_mae)
        def rec_pdb = file(rec.path_pdb)

        if (!rec_mae.exists()) error "FATAL: Receptor MAE file not found: ${rec.path_mae}"
        if (!rec_pdb.exists()) error "FATAL: Receptor PDB file not found: ${rec.path_pdb}"

        def ref_sdf = file(rec.ref_sdf)
        def ref_mae = file(rec.ref_mae)

        if (!ref_sdf.exists()) error "FATAL: Reference ligand SDF not found for ${target_id}: ${rec.ref_sdf}"
        if (!ref_mae.exists()) error "FATAL: Reference ligand MAE not found for ${target_id}: ${rec.ref_mae}"

        def ion_sdfs = rec.ion_sdfs ? rec.ion_sdfs.collect { file(it) } : []
        def ion_maes = rec.ion_maes ? rec.ion_maes.collect { file(it) } : []
        def cof_sdfs = rec.cofactor_sdfs ? rec.cofactor_sdfs.collect { file(it) } : []
        def cof_maes = rec.cofactor_maes ? rec.cofactor_maes.collect { file(it) } : []

        def meta = [
            id: target_id,
            frame: 1,
            run_name: params.dock_run_name,
            project: params.project_name,
            native_ligand: rec.native_ligand ?: "",
            ion_resnames: rec.ion_resnames ?: [],
            cofactor_resnames: rec.cofactor_resnames ?: []
        ]

        [ meta, rec_pdb.toAbsolutePath(), rec_mae.toAbsolutePath(), ref_sdf.toAbsolutePath(), ref_mae.toAbsolutePath(), ion_sdfs*.toAbsolutePath(), ion_maes*.toAbsolutePath(), cof_sdfs*.toAbsolutePath(), cof_maes*.toAbsolutePath() ]
    }

    ch_rec_pdb  = ch_targets.map { meta, pdb, mae, rsdf, rmae, isdf, imae, csdf, cmae -> [meta, pdb] }
    ch_rec_mae  = ch_targets.map { meta, pdb, mae, rsdf, rmae, isdf, imae, csdf, cmae -> [meta, mae] }
    ch_ref_sdf  = ch_targets.map { meta, pdb, mae, rsdf, rmae, isdf, imae, csdf, cmae -> [meta, rsdf] }
    ch_ref_mae  = ch_targets.map { meta, pdb, mae, rsdf, rmae, isdf, imae, csdf, cmae -> [meta, rmae] }
    ch_ion_sdfs = ch_targets.map { meta, pdb, mae, rsdf, rmae, isdf, imae, csdf, cmae -> [meta, isdf] }
    ch_ion_maes = ch_targets.map { meta, pdb, mae, rsdf, rmae, isdf, imae, csdf, cmae -> [meta, imae] }
    ch_cof_sdfs = ch_targets.map { meta, pdb, mae, rsdf, rmae, isdf, imae, csdf, cmae -> [meta, csdf] }
    ch_cof_maes = ch_targets.map { meta, pdb, mae, rsdf, rmae, isdf, imae, csdf, cmae -> [meta, cmae] }

    // 2. Independently batch pre-prepared ligands for Uni-Dock (.sdf) and Glide (.maegz)
    if (!planData.ligands_plan) { error "FATAL: Required field 'ligands_plan' missing in ${params.dock_plan}!" }
    ch_ligands_plan_file = Channel.fromPath(planData.ligands_plan, checkIfExists: true)

    if (cfg.dock_engine in ["unidock", "both"]) {
        BATCH_UNIDOCK_LIGANDS(
            params.project_name,
            ch_ligands_plan_file,
            cfg.unidock_batch_size
        )
        ch_unidock_manifest = BATCH_UNIDOCK_LIGANDS.out.manifest.flatMap { mf ->
            def parsed = new groovy.json.JsonSlurperClassic().parseText(mf.text)
            parsed.unidock_chunks ?: []
        }
        ch_sdf_map = BATCH_UNIDOCK_LIGANDS.out.sdf_chunks.flatten().map { f -> [ f.name, f ] }
        ch_chunks_sdf = ch_unidock_manifest
            .map { item -> [ item.file, item ] }
            .join(ch_sdf_map, by: 0)
            .map { sdf_name, item, sdf_file ->
                def chunk_meta = [
                    id: "c${item.chunk_idx}",
                    chunk_idx: item.chunk_idx,
                    receptor: item.receptor ?: "",
                    project: params.project_name
                ]
                [ chunk_meta, sdf_file, item.chunk_idx ]
            }
    } else {
        ch_chunks_sdf = Channel.empty()
    }

    if (cfg.dock_engine in ["glide", "both"]) {
        BATCH_GLIDE_LIGANDS(
            params.project_name,
            ch_ligands_plan_file,
            cfg.glide_batch_size
        )
        ch_glide_manifest = BATCH_GLIDE_LIGANDS.out.manifest.flatMap { mf ->
            def parsed = new groovy.json.JsonSlurperClassic().parseText(mf.text)
            parsed.glide_chunks ?: []
        }
        ch_mae_map = BATCH_GLIDE_LIGANDS.out.mae_chunks.flatten().map { f -> [ f.name, f ] }
        ch_chunks_mae = ch_glide_manifest
            .map { item -> [ item.file, item ] }
            .join(ch_mae_map, by: 0)
            .map { mae_name, item, mae_file ->
                def chunk_meta = [
                    id: "c${item.chunk_idx}",
                    chunk_idx: item.chunk_idx,
                    receptor: item.receptor ?: "",
                    project: params.project_name
                ]
                [ chunk_meta, mae_file ]
            }
    } else {
        ch_chunks_mae = Channel.empty()
    }

    // 3. Parallel Docking & Universal 3D-CNN Rescoring
    DOCK_LIBRARY(
        ch_rec_pdb,
        ch_ref_sdf,
        ch_chunks_sdf,
        ch_rec_mae,
        ch_ref_mae,
        ch_chunks_mae,
        ch_ion_sdfs,
        ch_ion_maes,
        ch_cof_sdfs,
        ch_cof_maes,
        cfg,
        (planData.mode == "self"),
        params.outdir,
        params.dock_run_name
    )

    // 4. Generate structured execution receipt
    DOCK_LIBRARY.out.receipt_entries
        .collectFile(name: 'dock_receipt.tsv', storeDir: params.outdir, newLine: true)

    // 5. Summarize results
    def bench_ligands_str = params.benchmark_ligands ? (params.benchmark_ligands instanceof List ? params.benchmark_ligands.join(" ") : params.benchmark_ligands) : ""
    ch_dock_plan = Channel.fromPath(params.dock_plan, checkIfExists: true)

    SUMMARIZE_DOCKING(
        params.project_name,
        ch_dock_plan,
        DOCK_LIBRARY.out.summary_files,
        params.native_ligand ?: "",
        bench_ligands_str
    )
}
