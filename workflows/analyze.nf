/*
 * workflows/analyze.nf
 * Independent trajectory analysis workflow (PBC fixing, RMSD, MMPBSA)
 */

include { TRJCONV                   } from '../modules/gromacs/trjconv'
include { MD_METRICS                } from '../modules/gromacs/md_metrics'
include { GMX_MMPBSA                } from '../modules/gromacs/mmpbsa'
include { CLUSTER_ENSEMBLE          } from '../subworkflows/cluster_ensemble'
include { EXTRACT_MEDOID_COMPLEXES  } from '../modules/analysis/extract_medoids'

workflow ANALYZE_WF {

    // MODE 1: Trajectory Cleaning (PBC whole -> center -> fit -> solvent strip)
    if (params.clean_plan) {
        def planFile = file(params.clean_plan)
        def planData = new groovy.json.JsonSlurperClassic().parseText(planFile.text)
        def cfg = planData.config
        def planList = planData.items

        ch_clean_in = Channel.fromList(planList).map { item ->
            def meta = [
                id: item.name,
                rec_id: item.rec_id,
                rep: item.rep,
                ligand: item.ligand ?: "",
                clean_dir: item.clean_dir,
                project: params.project_name
            ]
            def xtc_files = item.xtcs ? item.xtcs.collect { file(it) } : [ file(item.xtc) ]
            def dry_top_f = item.dry_top ? file(item.dry_top) : []
            [ meta, xtc_files, file(item.tpr), dry_top_f ]
        }

        TRJCONV(
            ch_clean_in,
            cfg.pbc_center,
            cfg.pbc_extract
        )

        TRJCONV.out.clean_traj.map { meta, clean_xtc, ref_pdb, clean_ndx ->
            def pub_dir = file(meta.clean_dir ?: "${params.outdir}/md_runs/${meta.rec_id}/rep_${meta.rep}/clean").toAbsolutePath()
            "${meta.id}\t${pub_dir}/${clean_xtc.name}\t${pub_dir}/${ref_pdb.name}\t${pub_dir}/${clean_ndx.name}"
        }.collectFile(name: 'clean_receipt.tsv', storeDir: params.outdir, newLine: true)

    } else if (params.extract_medoids_plan) {
        // MODE 1.5: Distributed Slurm Extraction of Medoid Complexes
        def planFile = file(params.extract_medoids_plan)
        def planData = new groovy.json.JsonSlurperClassic().parseText(planFile.text)
        def planList = planData instanceof Map ? planData.items : planData

        ch_medoids_in = Channel.fromList(planList).map { item ->
            def meta = [
                id: item.task_id,
                system: item.system_name,
                target: item.target_name,
                clustering: item.clustering_name,
                replicate_names: item.replicate_names,
                project: params.project_name
            ]
            def ref_pdb = file(item.ref_pdb)
            def xtcs = item.clean_xtcs.collect { file(it) }
            def tmpl_sdfs = item.template_sdfs ? item.template_sdfs.collect { file(it) } : []
            def spec_json = file(item.spec_json)
            [ meta, ref_pdb, xtcs, tmpl_sdfs, spec_json ]
        }

        EXTRACT_MEDOID_COMPLEXES(ch_medoids_in)

        EXTRACT_MEDOID_COMPLEXES.out.receipt.collectFile(
            name: 'extract_medoids_receipt.tsv',
            storeDir: params.outdir,
            keepHeader: false
        )

    } else if (params.cluster_plan) {
        // MODE 2: Ensemble Clustering on Clean Trajectories (Analytical Subworkflow)
        def planFile = file(params.cluster_plan)
        def planData = new groovy.json.JsonSlurperClassic().parseText(planFile.text)
        def cfg = planData.config
        def planList = planData.items

        ch_cluster_in = Channel.fromList(planList).map { item ->
            def align_grp = item.align_group
            def cluster_grp = item.cluster_group
            def clean_cluster_tag = cluster_grp.replaceAll(/[^a-zA-Z0-9_]/, '_')
            def meta = [
                id: item.task_id,
                system: item.system,
                ligand: item.ligand ?: "",
                align_group: align_grp,
                cluster_group: cluster_grp,
                cluster_group_tag: clean_cluster_tag,
                replicate_names: item.replicate_names,
                project: params.project_name
            ]
            def xtcs = item.clean_xtcs.collect { file(it) }
            def ref_pdb = file(item.ref_pdb)
            def ndx_f = item.ndx ? file(item.ndx) : []
            [ meta, ref_pdb, xtcs, ndx_f ]
        }

        CLUSTER_ENSEMBLE(ch_cluster_in, cfg)

        CLUSTER_ENSEMBLE.out.manifest.map { meta, manifest_json ->
            def clean_tag = meta.cluster_group_tag ?: meta.cluster_group.replaceAll(/[^a-zA-Z0-9_]/, '_')
            def published_manifest = "${params.outdir}/reports/clusters/${meta.system}/${meta.align_group}_${clean_tag}/${manifest_json.name}"
            "${meta.system}\t${meta.align_group}\t${meta.cluster_group}\t${published_manifest}"
        }.collectFile(name: 'cluster_receipt.tsv', storeDir: params.outdir, newLine: true)

    } else if (params.metrics_plan) {
        // MODE 3: Trajectory Metrics (RMSD, RMSF, Contacts)
        def planFile = file(params.metrics_plan)
        def planData = new groovy.json.JsonSlurperClassic().parseText(planFile.text)
        def cfg = planData.config
        def planList = planData.items

        ch_metrics_in = Channel.fromList(planList).map { item ->
            def meta = [
                id: item.name,
                rec_id: item.rec_id,
                rep: item.rep,
                ligand: item.ligand ?: "",
                cofactors: item.cofactors ?: [],
                metrics_dir: item.metrics_dir,
                project: params.project_name
            ]
            [ meta, file(item.clean_xtc), file(item.ref_pdb) ]
        }

        MD_METRICS(ch_metrics_in, cfg.metric_heavy, cfg.metric_hyd, cfg.metric_pol)

    } else if (params.mmpbsa_plan) {
        // MODE 4: Standalone MM-PBSA from DB
        def planFile = file(params.mmpbsa_plan)
        def planData = new groovy.json.JsonSlurperClassic().parseText(planFile.text)
        def cfg = planData.config
        def planList = planData.items

        ch_mmpbsa_in = Channel.fromList(planList).map { item ->
            def meta = [
                id: item.name,
                rec_id: item.rec_id,
                rep: item.rep,
                ligand: item.ligand ?: "",
                membrane_thickness: item.membrane_thickness,
                project: params.project_name
            ]
            [ meta, file(item.clean_xtc), file(item.ref_pdb), file(item.dry_prmtop), file(item.clean_ndx) ]
        }

        ch_templates = file(params.mmpbsa_templates)

        GMX_MMPBSA(
            ch_mmpbsa_in,
            ch_templates,
            cfg.start_ns,
            cfg.sample_interval_ps,
            cfg.temperature,
            cfg.salt_conc,
            cfg.membrane,
            cfg.per_residue_decomp,
            cfg.method,
            cfg.gb_model,
            cfg.emem,
            cfg.indi,
            cfg.fillratio
        )

        GMX_MMPBSA.out.pb_results.map { meta, pb_csv, pb_dat ->
            def pub_dir = file("${params.outdir}/reports/mmpbsa/${meta.id}_rep_${meta.rep}").toAbsolutePath()
            "${meta.rec_id}\t${meta.rep}\t${pub_dir}/${pb_csv.name}"
        }.collectFile(name: 'mmpbsa_receipt.tsv', storeDir: params.outdir, newLine: true)

    } else {
        error "FATAL: ANALYZE_WF requires an explicit JSON plan (--clean_plan, --extract_medoids_plan, --cluster_plan, --metrics_plan, or --mmpbsa_plan)."
    }
}
