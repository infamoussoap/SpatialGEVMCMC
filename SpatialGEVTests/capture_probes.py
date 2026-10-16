"""Supplement historical runs with JAX probe evidence, without outer fits."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bootstrap import CONFIG, OUTPUT, ROOT
from test_spatialgev import (load_saved_model, make_engine, np,
                             save_probe_evidence)


def capture(root, seeds):
    if root.is_relative_to(ROOT / 'reference_results'):
        raise ValueError('Capture probes on a writable copy of the results')
    for seed in seeds:
        case = root / f'seed_{seed}'
        model, inputs = load_saved_model(case)
        engine = make_engine(model)
        theta = np.asarray(inputs['probe_theta'])
        fields = np.asarray(inputs['probe_w'])
        offset = .001 * np.sin(np.arange(2 * model.n_vertices))
        records = []
        for t, w in zip(theta, fields):
            record = engine.evaluate(t, start=w - offset)
            if np.max(abs(record['w'] - (w - offset))) > 2e-6:
                raise RuntimeError('Saved conditional mode was not stationary')
            records.append(dict(w=record['w'], value=record['value'],
                                 gradient=record['gradient']))
        save_probe_evidence(case, engine, theta, fields, records)
        print(f'Captured three JAX probes for seed {seed}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=OUTPUT)
    parser.add_argument('--seeds', nargs='+', type=int,
                        default=CONFIG['seeds'])
    args = parser.parse_args()
    capture(args.root.resolve(), args.seeds)
