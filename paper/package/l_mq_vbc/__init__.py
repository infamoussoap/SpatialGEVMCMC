"""Joint variational mean corrections for sparse spatial GEV models."""
import jax

jax.config.update('jax_enable_x64', True)

from .adaptive import (ARVBCResult, AdaptiveRankVBC, DEFAULT_TOLERANCES,
                       metrics_pass, omitted_diagnostics)
from .basis import SpatialBasis
from .core import VBCSpatialGEV
from .full_rank import SparseCorrectionResult, SparseVariationalCorrection
from .reliability import numerical_checker
from .sparse_covariance import SelectedCovariance
from .summaries import MQSummaryProvider
from .support import gaussian_support_probabilities
from .variational import CorrectionResult, QuadratureEngine
from .variational import VariationalCorrection

__all__ = ['VBCSpatialGEV', 'SpatialBasis', 'VariationalCorrection',
           'CorrectionResult', 'QuadratureEngine', 'SelectedCovariance',
           'gaussian_support_probabilities', 'AdaptiveRankVBC', 'ARVBCResult',
           'DEFAULT_TOLERANCES', 'metrics_pass', 'omitted_diagnostics',
           'SparseCorrectionResult', 'SparseVariationalCorrection',
           'MQSummaryProvider', 'numerical_checker']
