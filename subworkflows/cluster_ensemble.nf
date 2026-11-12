/*
 * subworkflows/cluster_ensemble.nf
 * Pure analytical phase-space clustering (PCA/TICA + UMAP -> Basins -> Reporting)
 * Decoupled from physical structure extraction: 100% focused on coordinate partitioning.
 */

include { TRAJ_DIM_REDUCTION } from '../modules/analysis/dim_reduction'
include { CLUSTER_BASINS     } from '../modules/analysis/cluster_basins'
include { RENDER_REPORTS     } from '../modules/analysis/render_reports'

workflow CLUSTER_ENSEMBLE {
    take:
    ch_cluster_input // tuple val(meta), path(ref_pdb), path(xtc_files), path(ndx_file)
    cfg              // map: validated clustering configuration

    main:
    TRAJ_DIM_REDUCTION(
        ch_cluster_input,
        cfg.align_group,
        cfg.cluster_group,
        cfg.dim_reduction,
        cfg.start_ns,
        cfg.sample_interval_ps,
        cfg.tica_lag_ns,
        cfg.variance_cutoff,
        cfg.pocket_radius
    )

    ch_basins_in = TRAJ_DIM_REDUCTION.out.reduced_data.map { meta, proj, umap, eig, coords, time_map, feat_meta ->
        [ meta, umap, proj, coords, time_map ]
    }
    CLUSTER_BASINS(ch_basins_in, cfg.algorithm, cfg.n_clusters, cfg.rmsd_cutoff, cfg.min_pop)

    ch_render_in = ch_cluster_input.map { meta, ref_pdb, xtcs, ndx -> [ meta, ref_pdb ] }
        .join(TRAJ_DIM_REDUCTION.out.reduced_data.map { meta, proj, umap, eig, coords, time_map, feat_meta -> [ meta, umap, proj, time_map, feat_meta ] }, by: 0)
        .join(CLUSTER_BASINS.out.basins, by: 0)
        .map { meta, ref_pdb, umap, proj, time_map, feat_meta, medoids_json, labels ->
            [ meta, ref_pdb, umap, proj, labels, medoids_json, time_map, feat_meta ]
        }
    RENDER_REPORTS(ch_render_in, cfg.align_group, cfg.cluster_group, cfg.dim_reduction, cfg.algorithm, cfg.temp_k)

    emit:
    manifest = RENDER_REPORTS.out.reports.map { meta, html, png, pml, ref, manifest_json ->
        [ meta, manifest_json ]
    }
}
