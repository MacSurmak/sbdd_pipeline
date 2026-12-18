"""Explicit typed SQLAlchemy 2.0 column mixin for all 104 ADMET-AI 2.0.1 endpoints."""

from __future__ import annotations

from sqlalchemy import Float
from sqlalchemy.orm import Mapped, mapped_column


class AdmetAiColumnsMixin:
    """
    Declares every ADMET-AI 2.0.1 output endpoint (52 raw values + 52 DrugBank
    approved percentiles) as an explicit, typed, nullable SQL Float column.
    Zero JSON blobs: every endpoint supports direct SQL filtering and indexing.
    """

    # 11 ADMET-AI physicochemical and alert endpoints (raw)
    molecular_weight: Mapped[float | None] = mapped_column(Float, nullable=True)
    logp: Mapped[float | None] = mapped_column(Float, nullable=True)
    hydrogen_bond_acceptors: Mapped[float | None] = mapped_column(Float, nullable=True)
    hydrogen_bond_donors: Mapped[float | None] = mapped_column(Float, nullable=True)
    lipinski: Mapped[float | None] = mapped_column(Float, nullable=True)
    qed: Mapped[float | None] = mapped_column(Float, nullable=True)
    stereo_centers: Mapped[float | None] = mapped_column(Float, nullable=True)
    tpsa: Mapped[float | None] = mapped_column(Float, nullable=True)
    pains_alert: Mapped[float | None] = mapped_column(Float, nullable=True)
    brenk_alert: Mapped[float | None] = mapped_column(Float, nullable=True)
    nih_alert: Mapped[float | None] = mapped_column(Float, nullable=True)

    # 41 TDC ADMET endpoints (raw)
    ames: Mapped[float | None] = mapped_column(Float, nullable=True)
    bbb_martins: Mapped[float | None] = mapped_column(Float, nullable=True)
    bioavailability_ma: Mapped[float | None] = mapped_column(Float, nullable=True)
    cyp1a2_veith: Mapped[float | None] = mapped_column(Float, nullable=True)
    cyp2c19_veith: Mapped[float | None] = mapped_column(Float, nullable=True)
    cyp2c9_substrate_carbonmangels: Mapped[float | None] = mapped_column(Float, nullable=True)
    cyp2c9_veith: Mapped[float | None] = mapped_column(Float, nullable=True)
    cyp2d6_substrate_carbonmangels: Mapped[float | None] = mapped_column(Float, nullable=True)
    cyp2d6_veith: Mapped[float | None] = mapped_column(Float, nullable=True)
    cyp3a4_substrate_carbonmangels: Mapped[float | None] = mapped_column(Float, nullable=True)
    cyp3a4_veith: Mapped[float | None] = mapped_column(Float, nullable=True)
    carcinogens_lagunin: Mapped[float | None] = mapped_column(Float, nullable=True)
    clintox: Mapped[float | None] = mapped_column(Float, nullable=True)
    dili: Mapped[float | None] = mapped_column(Float, nullable=True)
    hia_hou: Mapped[float | None] = mapped_column(Float, nullable=True)
    nr_ar_lbd: Mapped[float | None] = mapped_column(Float, nullable=True)
    nr_ar: Mapped[float | None] = mapped_column(Float, nullable=True)
    nr_ahr: Mapped[float | None] = mapped_column(Float, nullable=True)
    nr_aromatase: Mapped[float | None] = mapped_column(Float, nullable=True)
    nr_er_lbd: Mapped[float | None] = mapped_column(Float, nullable=True)
    nr_er: Mapped[float | None] = mapped_column(Float, nullable=True)
    nr_ppar_gamma: Mapped[float | None] = mapped_column(Float, nullable=True)
    pampa_ncats: Mapped[float | None] = mapped_column(Float, nullable=True)
    pgp_broccatelli: Mapped[float | None] = mapped_column(Float, nullable=True)
    sr_are: Mapped[float | None] = mapped_column(Float, nullable=True)
    sr_atad5: Mapped[float | None] = mapped_column(Float, nullable=True)
    sr_hse: Mapped[float | None] = mapped_column(Float, nullable=True)
    sr_mmp: Mapped[float | None] = mapped_column(Float, nullable=True)
    sr_p53: Mapped[float | None] = mapped_column(Float, nullable=True)
    skin_reaction: Mapped[float | None] = mapped_column(Float, nullable=True)
    herg: Mapped[float | None] = mapped_column(Float, nullable=True)
    caco2_wang: Mapped[float | None] = mapped_column(Float, nullable=True)
    clearance_hepatocyte_az: Mapped[float | None] = mapped_column(Float, nullable=True)
    clearance_microsome_az: Mapped[float | None] = mapped_column(Float, nullable=True)
    half_life_obach: Mapped[float | None] = mapped_column(Float, nullable=True)
    hydrationfreeenergy_freesolv: Mapped[float | None] = mapped_column(Float, nullable=True)
    ld50_zhu: Mapped[float | None] = mapped_column(Float, nullable=True)
    lipophilicity_astrazeneca: Mapped[float | None] = mapped_column(Float, nullable=True)
    ppbr_az: Mapped[float | None] = mapped_column(Float, nullable=True)
    solubility_aqsoldb: Mapped[float | None] = mapped_column(Float, nullable=True)
    vdss_lombardo: Mapped[float | None] = mapped_column(Float, nullable=True)

    # 52 DrugBank approved-drug percentile columns
    molecular_weight_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    logp_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    hydrogen_bond_acceptors_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    hydrogen_bond_donors_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    lipinski_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    qed_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    stereo_centers_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    tpsa_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    pains_alert_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    brenk_alert_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    nih_alert_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    ames_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    bbb_martins_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    bioavailability_ma_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    cyp1a2_veith_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    cyp2c19_veith_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    cyp2c9_substrate_carbonmangels_drugbank_approved_percentile: Mapped[float | None] = (
        mapped_column(Float, nullable=True)
    )
    cyp2c9_veith_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    cyp2d6_substrate_carbonmangels_drugbank_approved_percentile: Mapped[float | None] = (
        mapped_column(Float, nullable=True)
    )
    cyp2d6_veith_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    cyp3a4_substrate_carbonmangels_drugbank_approved_percentile: Mapped[float | None] = (
        mapped_column(Float, nullable=True)
    )
    cyp3a4_veith_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    carcinogens_lagunin_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    clintox_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    dili_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    hia_hou_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    nr_ar_lbd_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    nr_ar_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    nr_ahr_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    nr_aromatase_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    nr_er_lbd_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    nr_er_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    nr_ppar_gamma_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    pampa_ncats_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    pgp_broccatelli_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    sr_are_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    sr_atad5_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    sr_hse_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    sr_mmp_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    sr_p53_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    skin_reaction_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    herg_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    caco2_wang_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    clearance_hepatocyte_az_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    clearance_microsome_az_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    half_life_obach_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    hydrationfreeenergy_freesolv_drugbank_approved_percentile: Mapped[float | None] = (
        mapped_column(Float, nullable=True)
    )
    ld50_zhu_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    lipophilicity_astrazeneca_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    ppbr_az_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    solubility_aqsoldb_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    vdss_lombardo_drugbank_approved_percentile: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
