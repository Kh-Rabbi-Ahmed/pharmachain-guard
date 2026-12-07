import argparse
import os
import warnings


def build_parser():
    parser = argparse.ArgumentParser(prog="pharmachain-guard")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--data", required=True)
    run.add_argument("--out", default="results")
    run.add_argument("--quick", action="store_true")
    run.add_argument("--only", nargs="*", default=None)
    run.add_argument("--skip", nargs="*", default=[])
    sub.add_parser("list")
    verify = sub.add_parser("verify-replay")
    verify.add_argument("--data", required=True)
    verify.add_argument("--artifacts", required=True)
    verify.add_argument("--output", default="replay_cross_runtime_result.json")
    verify.add_argument("--out", default="results")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    warnings.filterwarnings("ignore")
    if getattr(args, "quick", False):
        os.environ["QUICK"] = "1"
    os.environ["PCG_OUT"] = getattr(args, "out", "results")
    if args.command == "list":
        from . import experiments, state

        for fn in state.EXPERIMENTS:
            print(f"{fn.__name__:40s} {fn.title}")
        return 0
    os.environ["SCMS_CSV"] = args.data
    from . import experiments, state
    from .context import prepare_base
    from .data import prepare
    from .hardware import collect_hardware

    prepare(args.data)
    prepare_base()
    collect_hardware()
    if args.command == "verify-replay":
        from .cross_runtime import verify

        verify(args.artifacts, args.output)
        return 0
    names = [fn.__name__ for fn in state.EXPERIMENTS]
    unknown = [n for n in (args.only or []) + args.skip if n not in names]
    if unknown:
        raise SystemExit(f"unknown experiment names: {unknown}; available: {names}")
    for fn in state.EXPERIMENTS:
        if args.only is not None and fn.__name__ not in args.only:
            continue
        if fn.__name__ in args.skip:
            continue
        state.run_experiment(fn)
    state.R["finished"] = True
    state.save()
    print("failed experiments:", state.R.get("failed", []))
    return 1 if state.R.get("failed") else 0
