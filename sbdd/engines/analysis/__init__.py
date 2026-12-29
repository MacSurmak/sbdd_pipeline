"""Post-MD trajectory analysis engines and adapters (trjconv, RMSD/RMSF/contacts)."""

from sbdd.engines.analysis.adapters import (
    GROMACS_TRJCONV_ENGINE_NAME,
    MD_METRICS_ENGINE_NAME,
    GromacsTrjconvAdapter,
    MdMetricsAdapter,
    MdMetricsTaskConfig,
    TrjconvTaskConfig,
    register_analysis_adapters,
)
from sbdd.engines.analysis.metrics import (
    ContactSummaryRow,
    MdMetricsSummaryPayload,
    MoleculeRmsdStats,
    build_metrics_summary,
)

__all__ = [
    "GROMACS_TRJCONV_ENGINE_NAME",
    "MD_METRICS_ENGINE_NAME",
    "ContactSummaryRow",
    "GromacsTrjconvAdapter",
    "MdMetricsAdapter",
    "MdMetricsSummaryPayload",
    "MdMetricsTaskConfig",
    "MoleculeRmsdStats",
    "TrjconvTaskConfig",
    "build_metrics_summary",
    "register_analysis_adapters",
]
