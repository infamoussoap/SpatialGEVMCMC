"""Load the fixed Edinburgh target shared by the comparison methods."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from package.mcmc import ObservationData, PCPrior, SpatialGEV, TriMesh
from package.mcmc import XiConfig


def load_model():
    """Load the saved local data, mesh, and recorded UK model settings.

    Returns
    -------
    model : package.mcmc.SpatialGEV
        Local posterior target with the recorded priors and fixed offsets.
    """
    settings = json.loads((HERE / 'configuration.json').read_text())
    config = settings['model']
    data = ObservationData.load(HERE / 'data.npz')
    mesh = TriMesh.load(HERE / 'mesh.npz')

    return SpatialGEV(
        data, mesh=mesh, mu_prior=PCPrior(**config['mu_prior']),
        logsigma_prior=PCPrior(**config['logsigma_prior']),
        mu_intercept=config['mu_intercept'],
        logsigma_intercept=config['logsigma_intercept'],
        xi=XiConfig(**settings['xi']),
        coordinate_units=config['coordinate_units'],
        response_units=config['response_units'])
