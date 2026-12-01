"""Record complete warmup states without changing sampler transitions."""
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from .blocked import BlockedASISMCMC


class CheckpointedMCMC(BlockedASISMCMC):
    """Save discarded warmup states, random keys, dual state and pool draws.

    The inherited transition, reference updates and angle adaptation are
    unchanged. These records make interrupted adaptation recoverable.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.warmup_directory = None
        self.warmup_recorded = 0
        self.record_warmup = False

    def run(self, **kwargs):
        self.warmup_recorded = 0
        self.record_warmup = kwargs.get('resume_from') is None
        output = kwargs.get('output')
        self.warmup_directory = Path(output)/'warmup' if output else None
        return super().run(**kwargs)

    def _execute(self, state, reference, length, adapt):
        final, output = super()._execute(state, reference, length, adapt)
        if (not self.record_warmup or self.warmup_directory is None
                or self.warmup_recorded >= self.adaptation.warmup):
            return final, output

        first = self.warmup_recorded
        last = first+length
        assert last <= self.adaptation.warmup
        folder = self.warmup_directory
        folder.mkdir(exist_ok=True)
        index = len(self.adaptation_history)
        reference_file = ('initial_reference.npz' if not index else
                          f'adaptation/reference_{index:03d}.npz')
        metadata = dict(first_iteration=first+1, last_iteration=last,
            model_fingerprint=self.model.fingerprint,
            kernel_fingerprint=self.kernel_fingerprint,
            reference_file=reference_file, reference_digest=reference.digest,
            field_conditioning_log_h=(
                None if self.field_conditioning_log_h is None else
                np.asarray(self.field_conditioning_log_h).tolist()),
            adaptation_active=bool(adapt),
            saved_before_outer_boundary_angle_average_or_reference_update=True,
            adaptation=self.adaptation.to_dict(),
            adaptation_history=self.adaptation_history)
        arrays = {name: np.asarray(value) for name, value in
                  zip(('theta', 'logposterior', 'keys', 'angles', 'dual'),
                      final)}
        arrays.update(pool_theta=output[0], accepted=output[2],
                      accept_probability=output[3], invalid=output[5],
                      metadata=np.asarray(json.dumps(metadata)))
        path = folder/f'chunk_{first+1:05d}_{last:05d}.npz'
        if path.exists():
            raise FileExistsError('Warmup record already exists: '+str(path))

        with tempfile.NamedTemporaryFile(dir=folder, suffix='.npz',
                                          delete=False) as stream:
            temporary = Path(stream.name)
            try:
                np.savez_compressed(stream, **arrays)
                stream.flush()
                os.fsync(stream.fileno())
            except BaseException:
                temporary.unlink(missing_ok=True)
                raise

        temporary.replace(path)
        self.warmup_recorded = last
        return final, output
