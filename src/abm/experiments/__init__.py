"""Experiment layer: ensemble, เปรียบเทียบ scenario และ sensitivity (Plan.md §6.6, §7.5)

ชั้นนี้เรียก Julia engine (`abm.engine.run`) เท่านั้น model core ไม่รู้จักชั้นนี้
"""

from abm.experiments.compare import (
    Comparison,
    Multiplier,
    compare,
    comparison_frame,
    cumulative_multiplier,
    plot_impulse_response,
)
from abm.experiments.runner import Ensemble, baseline_of, run_ensemble, run_single

__all__ = [
    "Comparison",
    "Ensemble",
    "Multiplier",
    "baseline_of",
    "compare",
    "comparison_frame",
    "cumulative_multiplier",
    "plot_impulse_response",
    "run_ensemble",
    "run_single",
]
