/*
 * subworkflows/prepare_ligands.nf
 * Splits SDF library into parallel chunks and/or runs Schrodinger LigPrep
 */

include { LIGPREP } from '../modules/schrodinger/ligprep'

workflow PREPARE_LIGANDS {
    take:
    ch_lig_batches // channel: [ val(meta), path(spec_json), list(path(input_sdfs)) ]
    cfg            // map: validated preparation configuration from prep_plan.json
    outdir         // val: canonical project outdir

    main:
    LIGPREP(ch_lig_batches, cfg.ligand_ph, cfg.ligand_ph_tol, cfg.ligprep_ff, cfg.max_states, outdir)

    emit:
    receipt = LIGPREP.out.receipt
}
