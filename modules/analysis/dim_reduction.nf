/*
 * modules/analysis/dim_reduction.nf
 * Stage 1: In-memory coordinate streaming, on-the-fly Kabsch superimposition,
 * and dimensionality reduction (PCA/TICA + 2D UMAP).
 */

process TRAJ_DIM_REDUCTION {
    tag "${meta.id}"
    label 'process_medium'

    input:
    tuple val(meta), path(ref_pdb), path(xtc_files, stageAs: 'trajs_*/*'), path(ndx_file)
    val(align_group)
    val(cluster_group)
    val(dim_reduction)
    val(start_ns)
    val(sample_interval_ps)
    val(tica_lag_ns)
    val(variance_cutoff)
    val(pocket_radius)

    output:
    tuple val(meta), path("projections.npy"), path("umap_2d.npy"), path("eigenvalues.npy"), path("aligned_coords.npy"), path("frame_time_map.json"), path("feature_meta.json"), emit: reduced_data

    script:
    def lig_arg = meta.ligand ? "--ligand_resname ${meta.ligand}" : ""
    def ndx_arg = ndx_file ? "--ndx ${ndx_file}" : ""
    def reps_arg = meta.replicate_names instanceof List ? meta.replicate_names.join(' ') : meta.replicate_names
    """
    python3 ${projectDir}/workers/analysis/manifold.py \\
        --struct ${ref_pdb} \\
        --xtc ${xtc_files} \\
        --rep_names ${reps_arg} \\
        ${ndx_arg} \\
        --align_group "${align_group}" \\
        --cluster_group "${cluster_group}" \\
        ${lig_arg} \\
        --start_ns ${start_ns} \\
        --sample_interval_ps ${sample_interval_ps} \\
        --pocket_radius ${pocket_radius} \\
        --dim_reduction ${dim_reduction} \\
        --tica_lag_ns ${tica_lag_ns} \\
        --variance_cutoff ${variance_cutoff} \\
        --outdir .
    """
}
