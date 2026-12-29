"""Run one of the five CPU jobs or combine all fifteen signed neural fits."""

from pathlib import Path
import argparse
import os

import profile_bindings as lib


def run():
    parser = argparse.ArgumentParser()
    choose = parser.add_mutually_exclusive_group(required=True)
    choose.add_argument('--slot', type=int, choices=range(5))
    choose.add_argument('--audit', action='store_true')
    args = parser.parse_args()
    if not lib.FRESH:
        raise ValueError('Set C2_NEW_FITS=1 only for a fresh fit.')
    lib.verify()
    os.environ['THREADS'] = '4'
    import profiles22 as model

    origin = Path(os.environ['AIGIS_ROOT']) / 'phase22_2026-12-29/results/profiles'
    out = lib.output(origin)
    fits = out / 'fits'
    report = out / 'report'
    if args.audit:
        model.audit(fits, report)
        return
    model.torch.set_num_threads(4)
    model.torch.set_num_interop_threads(1)
    model.torch.use_deterministic_algorithms(True)
    bank = model.payload(Path(os.environ['C2_INPUT']))
    kind = model.KINDS[args.slot]
    for seed in model.SEEDS:
        model.fit(bank, kind, seed, fits)
    model.issue(bank, kind, fits, report)


if __name__ == '__main__':
    run()
