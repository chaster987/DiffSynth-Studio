from .base import QuantBackend, BackendConfig, QUANT_BACKENDS, register_quant_backend, check_differentiable, check_backend_contract
from .config import QuantizeConfig, MixedQuantizeConfig, QuantMethodSpec, QUANT_METHODS, register_quant_method, describe_quant_method
from .comm_flow_probe import (
    CommFlowProbe,
    GainRescueReport,
    LayerFlowStats,
    ResidualDecomposition,
    apply_parallel_gain_rescue,
    classify_dit_layer_role,
    compute_channel_gain_rescue,
    decompose_parallel_orthogonal,
    parse_block_index,
    verify_early_trajectory,
)
from .pareto import (
    AllocationResult,
    LayerOption,
    LayerProfile,
    ParetoQuantPlanner,
    estimate_safetensors_layer_bytes,
    solve_mckp_exact,
)
from . import backends
