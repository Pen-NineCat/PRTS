"""PA0 engine entry: fixed synthetic data, never accepts training or evaluation file paths."""

from __future__ import annotations

import argparse
from pathlib import Path

from polarenc.runner import configure_device, request_pause, stop_signals


def _parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest='command', required=True)
    for name in ('train', 'pause', 'plan-id', 'score', 'verify'):
        sub = commands.add_parser(name)
        sub.add_argument('--directory', type=Path, required=True, help='local PA0 run directory')
        if name != 'pause':
            sub.add_argument('--device', choices=('cpu', 'cuda:0'), default='cpu')
        if name == 'train':
            sub.add_argument('--resume', action='store_true')
            sub.add_argument('--step-cap', type=int, help='test-only new-update cap per cell')
        elif name == 'score':
            sub.add_argument('--approve-plan', required=True, help='copy the PA0 plan id explicitly')
            sub.add_argument('--cell-cap', type=int, help='test-only new-unit scoring cap')
    return root


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == 'pause':
        # The PA0-specific load/compatibility check runs on each train/resume.
        # Do not write a PA0 marker into another project's output directory.
        from .fixture_train import assert_pa0_directory

        assert_pa0_directory(args.directory)
        request_pause(args.directory)
        print('PA0 pause requested')
        return 0
    device = configure_device(args.device)
    if args.command == 'train':
        from .fixture_train import run_training

        with stop_signals() as stop:
            status = run_training(args.directory, device, resume=args.resume, stop=stop,
                                  max_new_steps_per_cell=args.step_cap)
        print(f'PA0 training: {status}')
    elif args.command == 'plan-id':
        from .fixture_train import load_plan

        print(load_plan(args.directory, device)['plan_id'])
    elif args.command == 'score':
        from .scoring import score

        with stop_signals() as stop:
            status = score(args.directory, device, approve_plan=args.approve_plan, stop=stop,
                           max_new_cells=args.cell_cap)
        print(f'PA0 synthetic evaluation: {status}')
    else:
        from .scoring import verify_scores

        report = verify_scores(args.directory, device)
        print(f"PA0 verified: {report['n_units']} units / {report['n_model_states']} model states")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
