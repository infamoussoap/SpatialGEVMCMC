"""SpatialGEV's Laplace/Gaussian inference for package.mcmc posteriors."""
from .model import CenteredGEV
from .laplace import LaplaceGEV, LaplaceResult

__all__ = ['CenteredGEV', 'LaplaceGEV', 'LaplaceResult']
__version__ = '0.1.0'
