from __future__ import annotations

import argparse
from bench.hermes_bench.runner import add_hermes_bench_subparser, cli_main


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m bench.hermes_bench")
    sub = parser.add_subparsers(dest="cmd", required=True)
    add_hermes_bench_subparser(sub)
    args = parser.parse_args()
    cli_main(args)


if __name__ == "__main__":
    main()
