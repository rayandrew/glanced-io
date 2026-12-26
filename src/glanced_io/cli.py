import argparse
import json
import os
import shlex
import sys
from pathlib import Path
from typing import Any

from glanced_io import config, launch


def _setting(text: str) -> tuple[str, Any]:
    name, separator, value = text.partition("=")
    if not separator:
        raise argparse.ArgumentTypeError(f"expected NAME=VALUE, got '{text}'")
    try:
        return name, json.loads(value)
    except json.JSONDecodeError:
        return name, value


def _load(args: argparse.Namespace, **extra: Any) -> config.Run:
    options = {name: getattr(args, name, None) for name in ("epochs", "max_steps", "years")}
    overrides = {name: value for name, value in options.items() if value is not None}
    return config.load_run(
        args.workload, args.version, args.site, args.nodes, overrides | dict(args.set) | extra
    )


def _launch(args: argparse.Namespace, run: config.Run, output_dir: Path, save, module, arguments, **options):
    command = launch.command(run, module, arguments, **options)
    if args.dry_run:
        print(shlex.join(command))
        return 0
    output_dir.mkdir(parents=True)
    save()
    return launch.execute(run, command, output_dir)


def list_workloads(args: argparse.Namespace) -> int:
    for name in config.names("workloads"):
        spec = config.load_workload(name)
        print(f"{name:12} {spec['nodes']:3} nodes  {spec['description']}")
    print(f"\nversions: {', '.join(config.versions())}\nsites: {', '.join(config.names('sites'))}")
    return 0


def run_training(args: argparse.Namespace, **extra: Any) -> int:
    run = _load(args, **extra)
    output_dir = launch.new_output_dir(run, "train")
    settings = run.train_config(output_dir)
    path = output_dir / "config.json"
    return _launch(
        args, run, output_dir, lambda: settings.save(path), "glanced_io.train", [str(path)], traced=args.trace
    )


def run_proxy(args: argparse.Namespace, **extra: Any) -> int:
    from glanced_io.data import make
    from glanced_io.proxy import config as proxy

    run = _load(args, **extra)
    output_dir = launch.new_output_dir(run, "proxy")
    generate = getattr(args, "generate", False)
    workload = proxy.workload(run, output_dir, args.num_files, generate)

    def prepare() -> None:
        if generate:
            make.create_train_dir(Path(workload["dataset"]["data_folder"]), **run.stripes)
        proxy.save(workload, output_dir)

    return _launch(
        args,
        run,
        output_dir,
        prepare,
        "dlio_benchmark.main",
        proxy.arguments(output_dir),
        traced=args.trace and not generate,
    )


def make_data(args: argparse.Namespace) -> int:
    from glanced_io.data import make

    run = _load(args)
    output_dir = launch.new_output_dir(run, "data")
    settings = run.data_config(output_dir, args.source, args.max_files)
    count = len(make.file_names(settings))
    print(f"{count} files, {count * make.bytes_per_file(settings) / 1e9:.1f} GB in {settings.data_dir}")
    path = output_dir / "config.json"
    return _launch(
        args,
        run,
        output_dir,
        lambda: settings.save(path),
        "glanced_io.data.make",
        [str(path)],
        ranks_per_node=run.site.data_ranks_per_node,
    )


def sweep(args: argparse.Namespace) -> int:
    runner = run_proxy if args.proxy else run_training
    for value in args.values:
        print(f"{args.setting} = {value}")
        name, parsed = _setting(f"{args.setting}={value}")
        if status := runner(args, **{name: parsed}):
            return status
    return 0


def show_stats(args: argparse.Namespace) -> int:
    from glanced_io.stats import summarize

    print(summarize(args.run_dir, args.top))
    return 0


def _parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("workload", help="a name from 'glanced-io list'")
    common.add_argument("version", help="original, optimized or tuned")
    common.add_argument(
        "--site",
        default=os.environ.get("GLANCED_IO_SITE", "local"),
        help="a file in configs/sites (default: $GLANCED_IO_SITE or local)",
    )
    common.add_argument("--nodes", type=int, help="default: the workload's node count")
    common.add_argument("--years", type=int, nargs="+", help="use only these years")
    common.add_argument(
        "--set", type=_setting, action="append", default=[], metavar="NAME=VALUE", help="change one setting"
    )
    common.add_argument("--dry-run", action="store_true", help="print the command and stop")

    training = argparse.ArgumentParser(add_help=False)
    training.add_argument("--epochs", type=int)
    training.add_argument("--max-steps", type=int, help="stop each epoch after this many steps")
    training.add_argument("--no-trace", dest="trace", action="store_false", help="run without DFTracer")

    files = argparse.ArgumentParser(add_help=False)
    files.add_argument("--num-files", type=int, help="use only this many proxy files")

    parser = argparse.ArgumentParser(prog="glanced-io", description="Tune I/O of weather model training.")
    commands = parser.add_subparsers(required=True)

    def add(name: str, action, summary: str, *parents: argparse.ArgumentParser) -> argparse.ArgumentParser:
        command = commands.add_parser(name, help=summary, description=summary, parents=parents)
        command.set_defaults(action=action)
        return command

    add("list", list_workloads, "show workloads, versions and sites")
    data = add("data", make_data, "write the training data", common)
    data.add_argument("--source", help="convert per-variable ERA5 files from this folder")
    data.add_argument("--max-files", type=int, help="write only the first files")
    add("run", run_training, "train a model", common, training)
    proxy = add("proxy", run_proxy, "run the I/O without a GPU, with DLIO", common, training, files)
    proxy.add_argument("--generate", action="store_true", help="write the proxy data and stop")
    sweeper = add("sweep", sweep, "run once for each value of a setting", common, training, files)
    sweeper.add_argument("setting", help="such as num_workers")
    sweeper.add_argument("values", nargs="+")
    sweeper.add_argument("--proxy", action="store_true", help="use the proxy in place of training")
    stats = add("stats", show_stats, "count and time the events in the traces of a run")
    stats.add_argument("run_dir", type=Path)
    stats.add_argument("--top", type=int, default=20)
    return parser


def main() -> int:
    args = _parser().parse_args()
    try:
        return args.action(args)
    except (config.ConfigError, FileNotFoundError, FileExistsError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
