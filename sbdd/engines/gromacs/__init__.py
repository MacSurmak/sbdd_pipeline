"""GROMACS MDP generation, index/restraints, grompp auditing, equilibration, and production workers."""

from sbdd.engines.gromacs.adapters import (
    GROMACS_EQUIL_ENGINE_NAME,
    GROMACS_PROD_ENGINE_NAME,
    GromacsEquilAdapter,
    GromacsEquilTaskConfig,
    GromacsMdpParams,
    GromacsProdChunkAdapter,
    GromacsProdChunkTaskConfig,
    register_gromacs_adapters,
)
from sbdd.engines.gromacs.equilibrate import EquilibrationRequest, run_equilibration
from sbdd.engines.gromacs.grompp import (
    GromppAuditRecord,
    parse_grompp_diagnostics,
    parse_maxwarn_spec,
    print_grompp_audit_jsonl,
    run_grompp_audited,
)
from sbdd.engines.gromacs.mdp import generate_mdp_protocol
from sbdd.engines.gromacs.prod_chunk import (
    ProdChunkRequest,
    parse_ns_per_day_from_log,
    run_prod_chunk,
)
from sbdd.engines.gromacs.runtime import (
    DEFAULT_MDP_TEMPLATES_DIR,
    GROMPP_TIMEOUT_S,
    MDRUN_TIMEOUT_S,
    dereference_posre_symlinks,
    materialize_mdp_protocol_if_requested,
    run_mdrun_live,
)

__all__ = [
    "DEFAULT_MDP_TEMPLATES_DIR",
    "GROMPP_TIMEOUT_S",
    "MDRUN_TIMEOUT_S",
    "GROMACS_EQUIL_ENGINE_NAME",
    "GROMACS_PROD_ENGINE_NAME",
    "EquilibrationRequest",
    "GromacsEquilAdapter",
    "GromacsEquilTaskConfig",
    "GromacsMdpParams",
    "GromacsProdChunkAdapter",
    "GromacsProdChunkTaskConfig",
    "GromppAuditRecord",
    "ProdChunkRequest",
    "dereference_posre_symlinks",
    "generate_mdp_protocol",
    "materialize_mdp_protocol_if_requested",
    "parse_grompp_diagnostics",
    "parse_maxwarn_spec",
    "parse_ns_per_day_from_log",
    "print_grompp_audit_jsonl",
    "register_gromacs_adapters",
    "run_equilibration",
    "run_grompp_audited",
    "run_mdrun_live",
    "run_prod_chunk",
]
