/*
 * workflows/md_setup.nf
 * Standalone setup routine to parametrize MD topologies
 */

include { SETUP_MD_SYSTEM   } from '../subworkflows/setup_md_system'
include { PUBLISH_MD_SYSTEM } from '../modules/amber/publish_md_system'

workflow MD_SETUP_WF {
    if (!params.md_plan) { error "FATAL: Parameter --md_plan is required for md-setup." }

    def planFile = file(params.md_plan)
    def planData = new groovy.json.JsonSlurperClassic().parseText(planFile.text)
    def cfg = planData.config
    def systemsList = planData.systems

    ch_targets = Channel.fromList(systemsList).map { target ->
        def meta = [
            id: target.id,
            lig_resname: target.lig_resname ?: "",
            ion_resnames: target.ion_resnames ?: [],
            cofactor_resnames: target.cofactor_resnames ?: [],
            prod_restraints_fc: cfg.prod_restraints_fc,
            prod_restraints_group: cfg.prod_restraints_group,
            project: params.project_name
        ]
        def rec_pdb = file(target.rec_pdb).toAbsolutePath()
        def lig_sdf = target.lig_sdf ? file(target.lig_sdf).toAbsolutePath() : []
        def lig_tmpl_sdf = target.lig_template_sdf ? file(target.lig_template_sdf).toAbsolutePath() : []
        def ion_sdfs = target.ion_sdfs ? target.ion_sdfs.collect { file(it).toAbsolutePath() } : []
        def cofactor_sdfs = target.cofactor_sdfs ? target.cofactor_sdfs.collect { file(it).toAbsolutePath() } : []
        def cof_tmpl_sdfs = target.cofactor_template_sdfs ? target.cofactor_template_sdfs.collect { file(it).toAbsolutePath() } : []
        def mol2s = target.mol2_paths.collect { file(it).toAbsolutePath() }
        def frcmods = target.frcmod_paths.collect { file(it).toAbsolutePath() }

        [ meta, rec_pdb, lig_sdf, lig_tmpl_sdf, ion_sdfs, cofactor_sdfs, cof_tmpl_sdfs, mol2s, frcmods ]
    }

    SETUP_MD_SYSTEM(ch_targets, cfg)

    PUBLISH_MD_SYSTEM(SETUP_MD_SYSTEM.out.system_ready)

    PUBLISH_MD_SYSTEM.out.map { meta, gro, top, ndx, posre, dry_prmtop, dry_top, hmr_report ->
        def sys_dir = file("${params.outdir}/systems/${meta.id}/md_topology").toAbsolutePath()
        def posre_list = posre instanceof List ? posre.collect { "${sys_dir}/${it.name}" }.join(',') : "${sys_dir}/${posre.name}"
        "${meta.id}\t${sys_dir}/${gro.name}\t${sys_dir}/${top.name}\t${sys_dir}/${ndx.name}\t${posre_list}\t${sys_dir}/${dry_top.name}\n"
    }.collectFile(name: 'md_setup_receipt.tsv', storeDir: params.outdir)
}
