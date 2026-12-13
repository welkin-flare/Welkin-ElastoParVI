"""Stage 4: Quantitative metrics and publication-ready visualization."""

from elasto_parvi.evaluation.metrics import (
    edge_gradient_restoration,
    evaluate_reconstruction,
    lesion_center_deviation,
    posterior_summary,
    relative_l2_error,
    uncertainty_calibration_metrics,
)
from elasto_parvi.evaluation.plotting import (
    plot_ablation_comparison,
    plot_reconstruction_panel,
    plot_training_curves,
    plot_uncertainty_calibration,
)

__all__ = [
    "edge_gradient_restoration",
    "evaluate_reconstruction",
    "lesion_center_deviation",
    "plot_ablation_comparison",
    "plot_reconstruction_panel",
    "plot_training_curves",
    "plot_uncertainty_calibration",
    "posterior_summary",
    "relative_l2_error",
    "uncertainty_calibration_metrics",
]
