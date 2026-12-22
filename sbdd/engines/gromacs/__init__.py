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

__all__ = [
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
    "generate_mdp_protocol",
    "parse_grompp_diagnostics",
    "parse_maxwarn_spec",
    "parse_ns_per_day_from_log",
    "print_grompp_audit_jsonl",
    "register_gromacs_adapters",
    "run_equilibration",
    "run_grompp_audited",
    "run_prod_chunk",
]
