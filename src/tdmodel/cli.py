"""Single entrypoint, so the same container image serves train / score / monitor everywhere
(local shell, GitLab CI, Airflow KubernetesPodOperator, Kubernetes CronJob, Vertex pipeline)."""
from __future__ import annotations

import argparse
import os
import sys

from tdmodel.config import load_config


def main(argv: list[str] | None = None) -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default="configs/default.yaml")
    common.add_argument("--tracking-uri", default=None, help="overrides MLFLOW_TRACKING_URI")

    p = argparse.ArgumentParser(prog="tdmodel", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("benchmark", parents=[common], help="development-only model comparison")
    b.add_argument("--output", default="outputs/benchmark.json")

    d = sub.add_parser("methodology", parents=[common], help="development split audit")
    d.add_argument("--output", default="outputs/methodology.json")

    t = sub.add_parser("train", parents=[common], help="train, gate, register, promote")
    t.add_argument("--strict", action="store_true", help="exit 2 if the gates fail")

    s = sub.add_parser("score", parents=[common], help="batch-score with the champion model")
    s.add_argument("--input", required=True)
    s.add_argument("--output", required=True)
    s.add_argument("--alias", default="champion")

    m = sub.add_parser("monitor", parents=[common], help="drift and performance report")
    m.add_argument("--input", required=True, help="the raw batch that was scored")
    m.add_argument("--scores", required=True, help="output of `tdmodel score`")
    m.add_argument("--out", default="outputs/drift_report.json")
    m.add_argument("--alias", default="champion")
    m.add_argument("--fail-on-alert", action="store_true", help="exit 1 on a PSI alert")

    sub.add_parser("rollback", parents=[common], help="restore previous approved version")
    promote = sub.add_parser("promote", parents=[common], help="approve a Vertex candidate")
    promote.add_argument("--version", required=True)
    args = p.parse_args(argv)
    if args.tracking_uri:
        os.environ["MLFLOW_TRACKING_URI"] = args.tracking_uri
    cfg = load_config(args.config)

    if args.cmd == "benchmark":
        from tdmodel.benchmark import run_benchmark

        run_benchmark(cfg, args.output)
    elif args.cmd == "methodology":
        from tdmodel.methodology import run_methodology

        run_methodology(cfg, args.output)
    elif args.cmd == "promote":
        from tdmodel.vertex import promote_version

        promote_version(cfg, args.version)
    elif args.cmd == "rollback":
        from tdmodel.registry import rollback

        print(rollback(cfg))
    elif args.cmd == "train":
        from tdmodel.train import run_training

        summary = run_training(cfg)
        if args.strict and not summary["gates_passed"]:
            print("Promotion gates failed; champion unchanged.", file=sys.stderr)
            return 2
    elif args.cmd == "score":
        from tdmodel.score import run_scoring

        run_scoring(cfg, args.input, args.output, args.alias)
    elif args.cmd == "monitor":
        from tdmodel.monitor import run_monitor

        report = run_monitor(cfg, args.input, args.scores, args.out, args.alias)
        if args.fail_on_alert and report["overall"] == "alert":
            return 1
    return 0
