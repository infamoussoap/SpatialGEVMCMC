"""Run the paper's sampler settings in a new, local experiment directory."""
import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from package._shared.paths import inside_root, target_paths
from package._shared.targets import load_target
from package.mcmc import sample
from package.mcmc import (CheckpointedMCMC, FiniteAdaptationConfig,
                           LaplaceConfig, LRSOLConfig)
from package._shared.assessment import assess_mcmc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['UK', 'France', 'Canada'])
    parser.add_argument('--output', type=Path)
    parser.add_argument('--resume-from', type=Path)
    parser.add_argument('--samples', type=int)
    parser.add_argument('--skip-assessment', action='store_true')
    args = parser.parse_args()
    paths = target_paths(ROOT, args.dataset)
    output = inside_root(args.output) if args.output else paths['mcmc']
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Use a new directory to preserve saved results')

    if args.samples is None:
        if args.resume_from:
            raise ValueError('Use --samples for a checkpoint continuation')

        from run_segmented_mcmc import run_case

        run_case(args.dataset, output)
        return

    model, audit, settings = load_target(args.dataset)
    run = dict(settings['run'])
    run['samples'] = settings['paper_retained_per_chain']
    if args.samples is not None:
        run['samples'] = args.samples

    checkpoint = (inside_root(args.resume_from)
                   if args.resume_from is not None else None)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'configuration.json').write_text(
        json.dumps(settings, indent=2) + '\n')
    (output / 'input_audit.json').write_text(
        json.dumps(audit, indent=2) + '\n')
    if args.dataset == 'France':
        engine = CheckpointedMCMC(model,
            lrsol=LRSOLConfig(**settings['lrsol']),
            centered=LRSOLConfig(**settings['centered']),
            adaptation=FiniteAdaptationConfig(**settings['adaptation']),
            laplace=LaplaceConfig(**settings['laplace']),
            shared_angles=settings['shared_angles'])
        result = engine.run(**run, seed=settings['seed'],
            output=output / 'posterior', resume_from=checkpoint, progress=True)
    else:
        result = sample(model, **run, seed=settings['seed'],
            output=output / 'posterior', resume_from=checkpoint,
            lrsol=settings['lrsol'], centered=settings['centered'],
            adaptation=settings['adaptation'], laplace=settings['laplace'],
            shared_angles=settings['shared_angles'])

    if not args.skip_assessment:
        assess_mcmc(output, model, result)


if __name__ == '__main__':
    main()
