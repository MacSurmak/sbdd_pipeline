/*
 * modules/schrodinger/epik_states.nf
 * Enumerates physiological aqueous Epik microstates once per organic Substance from 2D SMILES
 */

process EPIK_SUBSTANCE {
    tag "${meta.id}"

    input:
    tuple val(meta), path(spec_json)
    val(target_ph)
    val(ph_tolerance)
    val(max_states)
    val(outdir)

    output:
    path("substances/**"), emit: published_states
    path("epik_states_receipt.tsv"), emit: receipt

    script:
    """
    schrodinger run python3 ${projectDir}/workers/schrodinger/epik_states.py \\
        --spec_json ${spec_json} \\
        --outdir "${outdir}" \\
        --out_receipt epik_states_receipt.tsv \\
        --target_ph ${target_ph} \\
        --ph_tolerance ${ph_tolerance} \\
        --max_states ${max_states}
    """
}
