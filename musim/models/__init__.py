from .base import (
    EmbeddingModel,
    EvalContext,
    OddOneOutJudge,
    PairwiseModel,
    SimilarityModel,
)  # noqa: F401
from . import (
    alm2vec,
    baselines,
    iris,
    lalm,
    mert,
    omni_embed,
    wave,
)  # noqa: F401  (registration; heavy deps imported lazily)
