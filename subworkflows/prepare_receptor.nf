/*
 * subworkflows/prepare_receptor.nf
 * High-throughput parallel receptor preparation across Slurm cluster:
 * 1. EXTRACT_COMPLEX (Schrodinger): extracts pure protein PDB and full complex MAE (with cofactors & ligand).
 * 2. If membrane:
 *      IMMERS (Pure PPM 3.0 CLI): pure protein PDB -> oriented protein PDB + membrane_info.
 *      ORIENT_COMPLEX (Schrodinger): applies CA superposition matrix to the FULL complex structure,
 *          preserving all cofactors, bond orders, and relative native ligand geometry.
 *          Emits oriented receptor_raw.mae and ref_native.mae / ref_native.sdf.
 *    Else:
 *      Directly extracts receptor_raw.mae and ref_native.mae / ref_native.sdf.
 * 3. PREPWIZARD (Schrodinger): runs on receptor_raw.mae (protein + cofactors).
 * 4. If membrane:
 *      APPLY_MEMBRANE (Schrodinger Prime): injects implicit membrane slab properties for MM-GBSA.
 */

include { EXTRACT_COMPLEX } from "../modules/schrodinger/extract_complex"
include { IMMERS          } from "../modules/membrane/immers"
include { ORIENT_COMPLEX  } from "../modules/schrodinger/orient_complex"
include { PREPWIZARD      } from "../modules/schrodinger/prepwizard"
include { APPLY_MEMBRANE   } from "../modules/membrane/apply_membrane"
include { SPLIT_PREPARED   } from "../modules/schrodinger/split_prepared"

workflow PREPARE_RECEPTOR {
    take:
    ch_receptor // channel: [ val(meta), path(complex_file) ]
    cfg         // map: validated preparation configuration from prep_plan.json

    main:
    def membrane_enabled = cfg.membrane
    def target_ph = cfg.target_ph
    def ph_tol = cfg.ph_tolerance
    def min_rmsd = cfg.minimize_rmsd
    def cap_termini = cfg.cap_termini

    EXTRACT_COMPLEX(
        ch_receptor,
        membrane_enabled
    )

    if (membrane_enabled.toString() == 'true') {
        IMMERS(
            EXTRACT_COMPLEX.out.pure_protein_pdb,
            cfg.membrane_type,
            cfg.membrane_topo,
            cfg.membrane_chains
        )

        ch_orient_in = EXTRACT_COMPLEX.out.pure_protein_pdb
            .join(IMMERS.out.oriented_pdb)
            .join(EXTRACT_COMPLEX.out.complex_mae)

        ORIENT_COMPLEX(
            ch_orient_in
        )

        ch_prep_in  = ORIENT_COMPLEX.out.oriented_mae
        ch_mem_json = IMMERS.out.membrane_json
        ch_mem_txt  = IMMERS.out.membrane_txt
    } else {
        ch_prep_in  = EXTRACT_COMPLEX.out.complex_mae
        ch_mem_json = Channel.empty()
        ch_mem_txt  = Channel.empty()
    }

    ch_prep_with_spec = ch_prep_in.map { meta, complex_mae ->
        [ meta, complex_mae, file(meta.spec_json) ]
    }

    PREPWIZARD(
        ch_prep_with_spec,
        target_ph,
        ph_tol,
        min_rmsd,
        cap_termini
    )

    if (membrane_enabled.toString() == 'true') {
        ch_apply_in = PREPWIZARD.out.prepared_mae.join(ch_mem_txt)
        APPLY_MEMBRANE(ch_apply_in)
        ch_final_complex_mae = APPLY_MEMBRANE.out.prepared_mae
    } else {
        ch_final_complex_mae = PREPWIZARD.out.prepared_mae
    }

    ch_split_in = ch_final_complex_mae.map { meta, complex_mae ->
        [ meta, complex_mae, file(meta.spec_json) ]
    }

    SPLIT_PREPARED(ch_split_in)

    // Emit structured 3-column receipt strictly for ReceptorFrame
    ch_receipt_data = SPLIT_PREPARED.out.prepared_mae
        .join(SPLIT_PREPARED.out.prepared_pdb)
        .map { meta, r_mae, r_pdb ->
            def frame_dir = file("${params.outdir}/targets/${meta.target}/frames/${meta.name}").toAbsolutePath()
            def mae_abs = "${frame_dir}/${r_mae.name}"
            def pdb_abs = "${frame_dir}/${r_pdb.name}"
            "${meta.name}\t${mae_abs}\t${pdb_abs}"
        }

    ch_receipt_data.collectFile(name: 'prep_receipt.tsv', storeDir: params.outdir, newLine: true)
    SPLIT_PREPARED.out.poses_receipt.collectFile(name: 'prep_poses_receipt.tsv', storeDir: params.outdir, newLine: true)

    emit:
    prepared_mae     = SPLIT_PREPARED.out.prepared_mae
    membrane_json    = ch_mem_json
}
