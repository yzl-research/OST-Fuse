"""OST-Fuse: compact orthogonal subspace-temporal reference baseline for MTSAD."""

from .calibration import (
    calibrate_1d_stream,
    calibrate_2d_stream,
    compute_val_stats_1d,
    compute_val_stats_2d,
    log_damped_fusion,
    log_damped_single,
    reduce_channels,
)
from .model import (
    CausalDilatedTemporal,
    GlobalOrthonormalSubspace,
    OSTConfig,
    OSTFuse,
    initialize_global_eigh,
    principal_angle_drift_fro,
)

__all__ = [
    "OSTConfig",
    "GlobalOrthonormalSubspace",
    "CausalDilatedTemporal",
    "OSTFuse",
    "initialize_global_eigh",
    "principal_angle_drift_fro",
    "compute_val_stats_1d",
    "compute_val_stats_2d",
    "calibrate_1d_stream",
    "calibrate_2d_stream",
    "reduce_channels",
    "log_damped_single",
    "log_damped_fusion",
]
