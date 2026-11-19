/*
 * modules/amber/parmed.nf
 * Converts Amber prmtop/inpcrd to GROMACS topol.top and step3_input.gro
 */

process PARMED {
    tag "${meta.id}"

    input:
    tuple val(meta), path(prmtop), path(inpcrd)
    val(hmr_enabled)
    val(hmr_mode)
    val(hmr_mass)
    val(hmr_min_h_mass)
    val(hmr_heavy_mass_floor)
    val(hmr_rayleigh_c_tail)
    val(hmr_lincs_theta_crit_deg)
    val(hmr_resonance_margin)
    val(hmr_alpha_max)
    val(hmr_alpha_ceiling)
    val(dt_ps)
    val(temperature)

    output:
    tuple val(meta), path("topol.top"), path("step3_input.gro"), emit: gmx_system
    tuple val(meta), path("spectral_hmr_report.json"), emit: hmr_report

    script:
    def hmr_arg = (hmr_enabled.toString() == 'true') ? "--hmr --hmr_mode ${hmr_mode} --hmr_mass ${hmr_mass} --hmr_min_h_mass ${hmr_min_h_mass} --hmr_heavy_mass_floor ${hmr_heavy_mass_floor} --hmr_rayleigh_c_tail ${hmr_rayleigh_c_tail} --hmr_lincs_theta_crit_deg ${hmr_lincs_theta_crit_deg} --hmr_resonance_margin ${hmr_resonance_margin} --hmr_alpha_max ${hmr_alpha_max} --hmr_alpha_ceiling ${hmr_alpha_ceiling} --dt_ps ${dt_ps} --temperature ${temperature}" : ""
    """
    python3 ${projectDir}/workers/amber/parmed_gmx.py --prmtop ${prmtop} --inpcrd ${inpcrd} --hmr_report spectral_hmr_report.json ${hmr_arg}
    """
}

