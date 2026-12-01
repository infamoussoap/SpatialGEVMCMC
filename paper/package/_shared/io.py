"""JSON output for NumPy diagnostics and portable local paths."""
import json
from pathlib import Path

import numpy as np


def write_json(path, record):
    def convert(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, Path):
            return str(value)

        raise TypeError(type(value).__name__)

    Path(path).write_text(json.dumps(record, default=convert, indent=2,
                                     allow_nan=False) + '\n')
