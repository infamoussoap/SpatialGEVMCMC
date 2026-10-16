"""One sampler: median-reference blocked LR-SOL ASIS."""
from .blocked import BlockedASISMCMC
from .config import FiniteAdaptationConfig, LaplaceConfig, LRSOLConfig


def _settings(value, cls, defaults=None):
    if value is None or isinstance(value, dict):
        return cls(**{**(defaults or {}), **(value or {})})
    if not isinstance(value, cls):
        raise TypeError(f'Settings must be a dict or {cls.__name__}')
    return value


def sample(model, *, samples=5000, chains=5, seed=12345, output=None,
           chunk_size=250, resume_from=None, progress=True, lrsol=None,
           centered=None, adaptation=None, laplace=None, shared_angles=True,
           reference=None, initial_theta=None, initial_states=None):
    """Sample the exact spatial GEV posterior with median-reference ASIS.

    Parameters
    ----------
    model : SpatialGEV
        Observations, fixed mesh, and explicit prior settings.
    samples, chains : int
        Retained draws per chain and number of vectorized chains.
    seed : int
        Seed for fresh chain streams; continuation uses checkpoint keys.
    output : str or pathlib.Path, optional
        New or empty directory for draws and atomic checkpoints.
    chunk_size : int
        Iterations per output/checkpoint batch.
    resume_from : str or pathlib.Path, optional
        Frozen checkpoint to continue without further adaptation.
    progress : bool
        Print sampling progress.
    lrsol, centered, adaptation, laplace : dict or config object, optional
        Field, hyperparameter, warmup, and optimization settings.
    shared_angles : bool
        Pool acceptance across chains during discarded warmup.
    reference : GaussianReference, optional
        Precomputed initial reference for the same posterior coordinates.
    initial_theta : (model.dim,) np.ndarray, optional
        Initial optimization point when no reference is supplied.
    initial_states : (chains, model.dim) np.ndarray, optional
        Supported starting states for fresh chains.

    Returns
    -------
    result : MCMCResult
        Retained draws, diagnostics, and exact adaptation provenance.
    """
    engine = BlockedASISMCMC(
        model, lrsol=_settings(lrsol, LRSOLConfig),
        centered=_settings(centered, LRSOLConfig, {'total_angle': .3}),
        adaptation=_settings(adaptation, FiniteAdaptationConfig),
        laplace=_settings(laplace, LaplaceConfig), reference=reference,
        shared_angles=shared_angles)
    return engine.run(samples=samples, chains=chains, seed=seed, output=output,
                      chunk_size=chunk_size, resume_from=resume_from,
                      progress=progress, initial_theta=initial_theta,
                      initial_states=initial_states)
