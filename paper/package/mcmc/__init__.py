"""Spatial GEV inference using Laplace-reference split-HMC."""
import jax as _jax

_jax.config.update('jax_enable_x64', True)

from .blocked import BlockedASISMCMC
from .checkpointed import CheckpointedMCMC
from .config import (FiniteAdaptationConfig, LaplaceConfig, LRSOLConfig,
                     NormalPrior, XiConfig)
from .data import ObservationData
from .likelihood import return_level
from .mesh import TriMesh
from .model import SpatialGEV
from .priors import PCPrior
from .reference import GaussianReference
from .result import MCMCResult
from .sampling import sample

__version__ = '0.1.0'
__all__ = [
    'SpatialGEV', 'TriMesh', 'ObservationData', 'PCPrior', 'NormalPrior',
    'XiConfig', 'sample', 'MCMCResult', 'return_level', 'BlockedASISMCMC',
    'GaussianReference', 'LRSOLConfig', 'LaplaceConfig',
    'FiniteAdaptationConfig', 'CheckpointedMCMC'
]
