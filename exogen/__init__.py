"""EXO-GEN: hybrid 10-categorical + 120-continuous parametric alien face generator."""
from .morphometrics import (
    MORPHOMETRIC_DOMAINS,
    MORPHOMETRIC_LABELS,
    MORPHOMETRIC_NAMES,
    MORPHOMETRIC_SPECS,
    N_MORPHOMETRICS,
    measure_morphometrics,
    measure_morphometrics_dict,
)
from .expressions import (
    EXPRESSION_DESCRIPTIONS,
    EXPRESSION_LABELS,
    EXPRESSION_NAMES,
    EXPRESSION_SPECS,
    N_EXPRESSIONS,
    expression_channels,
    expression_envelope,
    normalize_expr,
)
from .latent import (
    CATEGORIES,
    CATEGORICAL_TRAITS,
    CAT_NAMES,
    CAT_OPTIONS,
    DIM_CATEGORY,
    DIM_NAMES,
    HEURISTIC_DIMS,
    INDIVIDUAL_DIMS,
    N_CATS,
    N_DIMS,
    SPECIES,
    SPECIES_NAMES,
    cats_to_indices,
    indices_to_cats,
    normalize_cats,
    observability_mask,
    sample,
    sample_genome,
    sample_individual,
    sample_individual_genome,
    sample_population,
    sample_population_genomes,
)

__all__ = [
    "AlienRenderPool",
    "AlienRenderer",
    "CATEGORIES",
    "CATEGORICAL_TRAITS",
    "CAT_NAMES",
    "CAT_OPTIONS",
    "DIM_CATEGORY",
    "DIM_NAMES",
    "EXPRESSION_DESCRIPTIONS",
    "EXPRESSION_LABELS",
    "EXPRESSION_NAMES",
    "EXPRESSION_SPECS",
    "HEURISTIC_DIMS",
    "INDIVIDUAL_DIMS",
    "MORPHOMETRIC_DOMAINS",
    "MORPHOMETRIC_LABELS",
    "MORPHOMETRIC_NAMES",
    "MORPHOMETRIC_SPECS",
    "N_CATS",
    "N_DIMS",
    "N_EXPRESSIONS",
    "N_MORPHOMETRICS",
    "RenderSettings",
    "SPECIES",
    "SPECIES_NAMES",
    "cats_to_indices",
    "expression_channels",
    "expression_envelope",
    "gpu_available",
    "indices_to_cats",
    "measure_morphometrics",
    "measure_morphometrics_dict",
    "normalize_cats",
    "normalize_expr",
    "observability_mask",
    "sample",
    "sample_genome",
    "sample_individual",
    "sample_individual_genome",
    "sample_population",
    "sample_population_genomes",
    "settings_for",
]


def __getattr__(name: str):
    if name in ("AlienRenderer", "RenderSettings", "settings_for"):
        from . import render as _render
        return getattr(_render, name)
    if name == "AlienRenderPool":
        from .realtime import AlienRenderPool
        return AlienRenderPool
    if name == "gpu_available":
        from .fast_gpu import gpu_available
        return gpu_available
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
