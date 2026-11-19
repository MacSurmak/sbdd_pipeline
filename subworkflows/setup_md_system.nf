/*
 * subworkflows/setup_md_system.nf
 * Full MD System Build: Extraction -> Amberization -> Membrane/Solvation -> GROMACS conversion -> Restraints
 */

include { MERGE_PDB         } from '../modules/amber/merge_pdb'
include { PACKMOL_MEMGEN    } from '../modules/membrane/packmol'
include { TLEAP             } from '../modules/amber/tleap'
include { TLEAP_DRY         } from '../modules/amber/tleap'
include { PARMED            } from '../modules/amber/parmed'
include { DECLASH           } from '../modules/membrane/declash'
include { NDX_POSRE         } from '../modules/gromacs/ndx_posre'

workflow SETUP_MD_SYSTEM {
    take:
    ch_targets // channel: [ meta, rec_pdb, lig_sdf, lig_tmpl_sdf, ion_sdfs, cofactor_sdfs, cof_tmpl_sdfs, mol2s, frcmods ]
    cfg        // map: validated md_setup configuration from md_setup_plan.json

    main:
    ch_merge_in = ch_targets.map { meta, rec_pdb, lig_sdf, lig_tmpl_sdf, ion_sdfs, cofactor_sdfs, cof_tmpl_sdfs, mol2s, frcmods ->
        [ meta, rec_pdb, lig_sdf, lig_tmpl_sdf, ion_sdfs, cofactor_sdfs, cof_tmpl_sdfs ]
    }

    MERGE_PDB(ch_merge_in, cfg.ss_cutoff)

    ch_dry_in = MERGE_PDB.out.complex_pdb
        .join(ch_targets.map { meta, rec_pdb, lig_sdf, lig_tmpl_sdf, ion_sdfs, cofactor_sdfs, cof_tmpl_sdfs, mol2s, frcmods -> [meta, mol2s, frcmods] })
    TLEAP_DRY(
        ch_dry_in,
        cfg.water_leaprc,
        cfg.ss_cutoff,
        cfg.protein_forcefield,
        cfg.gaff_forcefield,
        cfg.lipid_forcefield
    )

    if (cfg.membrane.toString() == 'true') {
        PACKMOL_MEMGEN(
            MERGE_PDB.out.complex_pdb,
            cfg.upper_lipids,
            cfg.upper_ratio,
            cfg.lower_lipids,
            cfg.lower_ratio,
            cfg.lipid_padding,
            cfg.box_padding,
            cfg.packmol_nloop,
            cfg.packmol_nloop_all,
            cfg.salt_conc
        )
        ch_tleap_pdb = PACKMOL_MEMGEN.out.mem_complex_pdb
    } else {
        ch_tleap_pdb = MERGE_PDB.out.complex_pdb
    }

    ch_tleap_in = ch_tleap_pdb
        .join(ch_targets.map { meta, rec_pdb, lig_sdf, lig_tmpl_sdf, ion_sdfs, cofactor_sdfs, cof_tmpl_sdfs, mol2s, frcmods -> [meta, mol2s, frcmods] })
        .map { meta, pdb, mol2s, frcmods ->
            [ meta, pdb, mol2s, frcmods ]
        }

    TLEAP(
        ch_tleap_in,
        cfg.water_leaprc,
        cfg.water_box,
        cfg.box_type,
        cfg.membrane,
        cfg.box_padding,
        cfg.ss_cutoff,
        cfg.salt_conc,
        cfg.protein_forcefield,
        cfg.gaff_forcefield,
        cfg.lipid_forcefield
    )

    PARMED(
        TLEAP.out.amber_system,
        cfg.hmr,
        cfg.hmr_mode,
        cfg.hmr_mass,
        cfg.hmr_min_h_mass,
        cfg.hmr_heavy_mass_floor,
        cfg.hmr_rayleigh_c_tail,
        cfg.hmr_lincs_theta_crit_deg,
        cfg.hmr_resonance_margin,
        cfg.hmr_alpha_max,
        cfg.hmr_alpha_ceiling,
        cfg.dt_ps,
        cfg.temperature
    )

    if (cfg.membrane.toString() == 'true') {
        ch_declash_in = PARMED.out.gmx_system
            .join(TLEAP_DRY.out.dry_amber.map { meta, dry_prmtop, dry_inpcrd -> [ meta, dry_prmtop ] })
            .map { meta, topol, gro, dry_prmtop -> [ meta, gro, topol, dry_prmtop ] }
        DECLASH(
            ch_declash_in,
            cfg.declash_cutoff,
            cfg.declash_niter,
            cfg.declash_damping,
            cfg.declash_max_move,
            cfg.declash_jitter,
            cfg.declash_tol
        )
        ch_final_gro = DECLASH.out.declashed_gro
    } else {
        ch_final_gro = PARMED.out.gmx_system.map { meta, topol, gro -> [ meta, gro ] }
    }

    ch_ndx_in = ch_final_gro
        .join(PARMED.out.gmx_system.map { meta, topol, gro -> [ meta, topol ] })
        .join(TLEAP_DRY.out.dry_amber.map { meta, dry_prmtop, dry_inpcrd -> [ meta, dry_prmtop ] })
    NDX_POSRE(ch_ndx_in, cfg.restraints_fc)

    ch_system_ready = ch_final_gro
        .join(NDX_POSRE.out.restraints)
        .join(TLEAP_DRY.out.dry_amber.map { meta, dry_prmtop, dry_inpcrd -> [meta, dry_prmtop] })
        .join(PARMED.out.hmr_report)
        .map { meta, gro, ndx, topol, posre_files, dry_prmtop, hmr_report ->
            [ meta, gro, topol, ndx, posre_files, dry_prmtop, hmr_report ]
        }

    emit:
    system_ready = ch_system_ready
}
