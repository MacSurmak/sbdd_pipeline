/*
 * modules/analysis/extract_medoids.nf
 * Distributed Slurm process: extracts medoid complexes (Receptor, Ligand, Cofactors)
 * directly in $SLURM_TMPDIR without master node I/O bottlenecks.
 */

process EXTRACT_MEDOID_COMPLEXES {
    tag "${meta.id}"

    input:
    tuple val(meta), path(ref_pdb), path(xtc_files, stageAs: 'trajs_*/*'), path(template_sdfs, stageAs: 'tmpls_*/*'), path(spec_json)

    output:
    path("targets/**"), emit: published_frames
    path("substances/**"), emit: published_substances
    path("extract_medoids_receipt.tsv"), emit: receipt

    script:
    def reps_arg = meta.replicate_names instanceof List ? meta.replicate_names.join(' ') : meta.replicate_names
    def tmpl_arg = (template_sdfs && template_sdfs.size() > 0) ? "--template_sdfs ${template_sdfs}" : ""
    """
    python3 ${projectDir}/workers/analysis/medoids_extractor.py \\
        --spec ${spec_json} \\
        --ref_pdb ${ref_pdb} \\
        --xtcs ${xtc_files} \\
        --rep_names ${reps_arg} \\
        ${tmpl_arg} \\
        --outdir .
    """
}
