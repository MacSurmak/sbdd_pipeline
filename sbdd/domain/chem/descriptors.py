"""Pure RDKit 2D physicochemical, drug-likeness, SA Score, and structural alert descriptors."""

from __future__ import annotations

from dataclasses import dataclass
import functools
import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Final

from rdkit import Chem
from rdkit.Chem import FilterCatalog, QED, RDConfig, rdMolDescriptors

PHYSCHEM_SCHEMA_VERSION: Final[str] = "rdkit_physchem_v1"
_SA_SCORE_FLOAT_DIGITS: Final[int] = 4
_LE_FLOAT_DIGITS: Final[int] = 4
_LIPINSKI_MAX_MW: Final[float] = 500.0
_LIPINSKI_MAX_CLOGP: Final[float] = 5.0
_LIPINSKI_MAX_HBD: Final[int] = 5
_LIPINSKI_MAX_HBA: Final[int] = 10
_VEBER_MAX_ROT_BONDS: Final[int] = 10
_VEBER_MAX_TPSA: Final[float] = 140.0

PHYSCHEM_EXPORT_COLUMNS: Final[tuple[str, ...]] = (
    "mw",
    "exact_mw",
    "clogp",
    "tpsa",
    "hbd",
    "hba",
    "rotatable_bonds",
    "heavy_atoms",
    "ring_count",
    "aromatic_ring_count",
    "fsp3",
    "qed",
    "sa_score",
    "lipinski_violations",
    "lipinski_passed",
    "veber_violations",
    "veber_passed",
    "pains_count",
    "pains_passed",
    "pains_alerts",
    "brenk_count",
    "brenk_passed",
    "brenk_alerts",
    "nih_count",
    "nih_passed",
    "nih_alerts",
)

# Canonical ADMET-AI 2.0.1 endpoint catalog: (admet_ai_csv_column, sql_column_name).
# Covers all 52 base endpoints (11 physchem/alerts + 41 TDC ADMET tasks).
ADMET_AI_BASE_ENDPOINTS: Final[tuple[tuple[str, str], ...]] = (
    ("molecular_weight", "molecular_weight"),
    ("logP", "logp"),
    ("hydrogen_bond_acceptors", "hydrogen_bond_acceptors"),
    ("hydrogen_bond_donors", "hydrogen_bond_donors"),
    ("Lipinski", "lipinski"),
    ("QED", "qed"),
    ("stereo_centers", "stereo_centers"),
    ("tpsa", "tpsa"),
    ("PAINS_alert", "pains_alert"),
    ("BRENK_alert", "brenk_alert"),
    ("NIH_alert", "nih_alert"),
    ("AMES", "ames"),
    ("BBB_Martins", "bbb_martins"),
    ("Bioavailability_Ma", "bioavailability_ma"),
    ("CYP1A2_Veith", "cyp1a2_veith"),
    ("CYP2C19_Veith", "cyp2c19_veith"),
    ("CYP2C9_Substrate_CarbonMangels", "cyp2c9_substrate_carbonmangels"),
    ("CYP2C9_Veith", "cyp2c9_veith"),
    ("CYP2D6_Substrate_CarbonMangels", "cyp2d6_substrate_carbonmangels"),
    ("CYP2D6_Veith", "cyp2d6_veith"),
    ("CYP3A4_Substrate_CarbonMangels", "cyp3a4_substrate_carbonmangels"),
    ("CYP3A4_Veith", "cyp3a4_veith"),
    ("Carcinogens_Lagunin", "carcinogens_lagunin"),
    ("ClinTox", "clintox"),
    ("DILI", "dili"),
    ("HIA_Hou", "hia_hou"),
    ("NR-AR-LBD", "nr_ar_lbd"),
    ("NR-AR", "nr_ar"),
    ("NR-AhR", "nr_ahr"),
    ("NR-Aromatase", "nr_aromatase"),
    ("NR-ER-LBD", "nr_er_lbd"),
    ("NR-ER", "nr_er"),
    ("NR-PPAR-gamma", "nr_ppar_gamma"),
    ("PAMPA_NCATS", "pampa_ncats"),
    ("Pgp_Broccatelli", "pgp_broccatelli"),
    ("SR-ARE", "sr_are"),
    ("SR-ATAD5", "sr_atad5"),
    ("SR-HSE", "sr_hse"),
    ("SR-MMP", "sr_mmp"),
    ("SR-p53", "sr_p53"),
    ("Skin_Reaction", "skin_reaction"),
    ("hERG", "herg"),
    ("Caco2_Wang", "caco2_wang"),
    ("Clearance_Hepatocyte_AZ", "clearance_hepatocyte_az"),
    ("Clearance_Microsome_AZ", "clearance_microsome_az"),
    ("Half_Life_Obach", "half_life_obach"),
    ("HydrationFreeEnergy_FreeSolv", "hydrationfreeenergy_freesolv"),
    ("LD50_Zhu", "ld50_zhu"),
    ("Lipophilicity_AstraZeneca", "lipophilicity_astrazeneca"),
    ("PPBR_AZ", "ppbr_az"),
    ("Solubility_AqSolDB", "solubility_aqsoldb"),
    ("VDss_Lombardo", "vdss_lombardo"),
)

ADMET_AI_PERCENTILE_SUFFIX: Final[str] = "_drugbank_approved_percentile"

# All 104 ADMET-AI 2.0.1 output columns: 52 raw predictions + 52 DrugBank percentiles.
ADMET_AI_ALL_COLUMNS: Final[tuple[tuple[str, str], ...]] = ADMET_AI_BASE_ENDPOINTS + tuple(
    (f"{csv_col}{ADMET_AI_PERCENTILE_SUFFIX}", f"{sql_col}{ADMET_AI_PERCENTILE_SUFFIX}")
    for csv_col, sql_col in ADMET_AI_BASE_ENDPOINTS
)

ADMET_AI_ENGINE_NAME: Final[str] = "admet_ai"
ADMET_AI_MODEL_VERSION: Final[str] = "2.0.1"

ADMET_AI_EXPORT_COLUMNS: Final[tuple[tuple[str, str], ...]] = tuple(
    (f"admet_{csv_col}", sql_col) for csv_col, sql_col in ADMET_AI_ALL_COLUMNS
)


def compute_admet_ai_param_hash(*, model_version: str = ADMET_AI_MODEL_VERSION) -> str:
    """Computes deterministic SHA-256 cache key for ADMET-AI 104-endpoint inference."""
    payload = {
        "engine": ADMET_AI_ENGINE_NAME,
        "model_version": model_version,
        "columns": [sql_col for _, sql_col in ADMET_AI_ALL_COLUMNS],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class PhyschemProfile:
    """Deterministic 2D RDKit physicochemical, drug-likeness, SA, and filter profile."""

    mw: float
    exact_mw: float
    clogp: float
    tpsa: float
    hbd: int
    hba: int
    rotatable_bonds: int
    heavy_atoms: int
    ring_count: int
    aromatic_ring_count: int
    fsp3: float
    qed: float
    sa_score: float
    lipinski_violations: int
    lipinski_passed: bool
    veber_violations: int
    veber_passed: bool
    pains_count: int
    pains_passed: bool
    pains_alerts: str | None
    brenk_count: int
    brenk_passed: bool
    brenk_alerts: str | None
    nih_count: int
    nih_passed: bool
    nih_alerts: str | None

    def to_column_dict(self) -> dict[str, float | int | bool | str | None]:
        """Returns a typed column mapping aligned 1-to-1 with `PHYSCHEM_EXPORT_COLUMNS`."""
        return {
            "mw": self.mw,
            "exact_mw": self.exact_mw,
            "clogp": self.clogp,
            "tpsa": self.tpsa,
            "hbd": self.hbd,
            "hba": self.hba,
            "rotatable_bonds": self.rotatable_bonds,
            "heavy_atoms": self.heavy_atoms,
            "ring_count": self.ring_count,
            "aromatic_ring_count": self.aromatic_ring_count,
            "fsp3": self.fsp3,
            "qed": self.qed,
            "sa_score": self.sa_score,
            "lipinski_violations": self.lipinski_violations,
            "lipinski_passed": self.lipinski_passed,
            "veber_violations": self.veber_violations,
            "veber_passed": self.veber_passed,
            "pains_count": self.pains_count,
            "pains_passed": self.pains_passed,
            "pains_alerts": self.pains_alerts,
            "brenk_count": self.brenk_count,
            "brenk_passed": self.brenk_passed,
            "brenk_alerts": self.brenk_alerts,
            "nih_count": self.nih_count,
            "nih_passed": self.nih_passed,
            "nih_alerts": self.nih_alerts,
        }


def compute_physchem_param_hash() -> str:
    """Computes a deterministic SHA-256 hash for the RDKit physchem descriptor contract."""
    payload = {
        "schema_version": PHYSCHEM_SCHEMA_VERSION,
        "columns": list(PHYSCHEM_EXPORT_COLUMNS),
        "filters": ["PAINS", "BRENK", "NIH"],
        "sa_score": "ertl_schuffenhauer",
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@functools.lru_cache(maxsize=1)
def _load_sascorer_module() -> ModuleType:
    sa_path = Path(RDConfig.RDContribDir) / "SA_Score" / "sascorer.py"
    if not sa_path.is_file():
        raise RuntimeError(
            f"RDKit SA_Score module not found at expected contrib path: {sa_path}"
        )
    spec = importlib.util.spec_from_file_location("_sbdd_rdkit_sascorer", sa_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to create module spec for RDKit sascorer: {sa_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@functools.lru_cache(maxsize=3)
def _build_filter_catalog(catalog_kind: str) -> FilterCatalog.FilterCatalog:
    params = FilterCatalog.FilterCatalogParams()
    if catalog_kind == "PAINS":
        params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    elif catalog_kind == "BRENK":
        params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    elif catalog_kind == "NIH":
        params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.NIH)
    else:
        raise ValueError(f"Unsupported RDKit filter catalog kind: {catalog_kind!r}")
    return FilterCatalog.FilterCatalog(params)


def _evaluate_catalog(mol: Chem.Mol, catalog_kind: str) -> tuple[int, bool, str | None]:
    catalog = _build_filter_catalog(catalog_kind)
    matches = catalog.GetMatches(mol)
    names = sorted({str(entry.GetDescription()) for entry in matches})
    count = len(names)
    alerts_str = "; ".join(names) if names else None
    return count, count == 0, alerts_str


def _parse_smiles_strict(smiles: str) -> Chem.Mol:
    text = smiles.strip()
    if not text:
        raise ValueError("Cannot compute 2D descriptors for an empty SMILES string.")
    mol = Chem.MolFromSmiles(text)
    if mol is None:
        raise ValueError(f"RDKit failed to parse SMILES string: {smiles!r}")
    return mol


def compute_heavy_atom_count(smiles: str) -> int:
    """Computes the exact non-hydrogen heavy atom count from a SMILES string."""
    mol = _parse_smiles_strict(smiles)
    count = int(mol.GetNumHeavyAtoms())
    if count <= 0:
        raise ValueError(f"Molecule has zero heavy atoms: {smiles!r}")
    return count


def compute_ligand_efficiency(vina_affinity: float, heavy_atoms: int) -> float:
    """Computes Ligand Efficiency LE = -dG / N_heavy (kcal/mol per heavy atom)."""
    if heavy_atoms <= 0:
        raise ValueError(f"heavy_atoms must be > 0 to compute Ligand Efficiency, got {heavy_atoms}")
    return round(-float(vina_affinity) / float(heavy_atoms), _LE_FLOAT_DIGITS)


def compute_physchem_profile(smiles: str) -> PhyschemProfile:
    """Computes full RDKit physicochemical, drug-likeness, SA Score, and medchem alert profile."""
    mol = _parse_smiles_strict(smiles)
    heavy_atoms = int(mol.GetNumHeavyAtoms())
    if heavy_atoms <= 0:
        raise ValueError(f"Molecule has zero heavy atoms: {smiles!r}")

    mol_with_h = Chem.AddHs(mol)
    mw = round(sum(float(atom.GetMass()) for atom in mol_with_h.GetAtoms()), 4)
    exact_mw = round(float(rdMolDescriptors.CalcExactMolWt(mol)), 4)
    clogp = round(float(rdMolDescriptors.CalcCrippenDescriptors(mol)[0]), 4)
    tpsa = round(float(rdMolDescriptors.CalcTPSA(mol)), 4)
    hbd = int(rdMolDescriptors.CalcNumHBD(mol))
    hba = int(rdMolDescriptors.CalcNumHBA(mol))
    rot_bonds = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
    ring_count = int(rdMolDescriptors.CalcNumRings(mol))
    aromatic_rings = int(rdMolDescriptors.CalcNumAromaticRings(mol))
    fsp3 = round(float(rdMolDescriptors.CalcFractionCSP3(mol)), 4)
    qed_val = round(float(QED.qed(mol)), 4)

    sa_mod = _load_sascorer_module()
    sa_val = round(float(sa_mod.calculateScore(mol)), _SA_SCORE_FLOAT_DIGITS)

    lipinski_viol = (
        int(mw > _LIPINSKI_MAX_MW)
        + int(clogp > _LIPINSKI_MAX_CLOGP)
        + int(hbd > _LIPINSKI_MAX_HBD)
        + int(hba > _LIPINSKI_MAX_HBA)
    )
    veber_viol = int(rot_bonds > _VEBER_MAX_ROT_BONDS) + int(tpsa > _VEBER_MAX_TPSA)

    pains_count, pains_passed, pains_alerts = _evaluate_catalog(mol, "PAINS")
    brenk_count, brenk_passed, brenk_alerts = _evaluate_catalog(mol, "BRENK")
    nih_count, nih_passed, nih_alerts = _evaluate_catalog(mol, "NIH")

    return PhyschemProfile(
        mw=mw,
        exact_mw=exact_mw,
        clogp=clogp,
        tpsa=tpsa,
        hbd=hbd,
        hba=hba,
        rotatable_bonds=rot_bonds,
        heavy_atoms=heavy_atoms,
        ring_count=ring_count,
        aromatic_ring_count=aromatic_rings,
        fsp3=fsp3,
        qed=qed_val,
        sa_score=sa_val,
        lipinski_violations=lipinski_viol,
        lipinski_passed=lipinski_viol <= 1,
        veber_violations=veber_viol,
        veber_passed=veber_viol == 0,
        pains_count=pains_count,
        pains_passed=pains_passed,
        pains_alerts=pains_alerts,
        brenk_count=brenk_count,
        brenk_passed=brenk_passed,
        brenk_alerts=brenk_alerts,
        nih_count=nih_count,
        nih_passed=nih_passed,
        nih_alerts=nih_alerts,
    )
