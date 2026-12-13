"""Stage 2-3: Dual-branch Equinox networks and M-particle vmap ensemble container."""

from elasto_parvi.models.ensemble import (
    create_particle_ensemble,
    ensemble_function_outputs,
    ensemble_predict_fields,
    eval_single_particle_function,
    extract_particle,
    pack_function_vector,
    static_vmap_axes,
    unpack_function_vector,
)
from elasto_parvi.models.networks import (
    DisplacementNet,
    ElasticityPINN,
    ModulusNet,
    partition_trainable,
    trainable_filter_spec,
)
from elasto_parvi.models.rff import RandomFourierFeatures

__all__ = [
    "DisplacementNet",
    "ElasticityPINN",
    "ModulusNet",
    "RandomFourierFeatures",
    "create_particle_ensemble",
    "ensemble_function_outputs",
    "ensemble_predict_fields",
    "eval_single_particle_function",
    "extract_particle",
    "pack_function_vector",
    "partition_trainable",
    "static_vmap_axes",
    "trainable_filter_spec",
    "unpack_function_vector",
]