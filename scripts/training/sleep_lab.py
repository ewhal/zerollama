#!/usr/bin/env python3
"""Prepare probes, evaluate lab models, and gate SLEEP retention reports.

Evaluation runs inference only. Promote/rollback explicitly update local sleep references; no server is started.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training_sleep_eval import fixture_items, make_fixture, make_development_fixture, retention_gate, score_answers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fixture = commands.add_parser("fixture")
    fixture.add_argument("--profile", choices=("legacy", "development_v1"), default="legacy")
    teacher = commands.add_parser("check-teacher", help="diagnose privileged answers on training examples only")
    teacher.add_argument("--fixture", type=Path, required=True)
    teacher.add_argument("--cycle", type=int, choices=range(1, 6), required=True)
    teacher.add_argument("--model", required=True)
    teacher.add_argument("--revision", required=True)
    teacher.add_argument("--adapter", type=Path, help="frozen parent adapter, never the newly trained candidate")
    teacher.add_argument("--max-tokens", type=int, default=32)
    teacher.add_argument("--context-length", type=int, default=512)
    teacher.add_argument("--seed", type=int, default=0)
    teacher.add_argument("--teacher-context", choices=("system_reference_v1", "user_reference_v1"), default="system_reference_v1")
    parity = commands.add_parser("compare-export", help="diagnose per-probe export differences without changing assessments")
    parity.add_argument("--fixture", type=Path, required=True)
    parity.add_argument("--cycle", type=int, choices=range(1, 6), required=True)
    parity.add_argument("--candidate", type=Path, required=True)
    parity.add_argument("--exported", type=Path, required=True)
    experiment = commands.add_parser("summarize")
    experiment.add_argument("--manifest", type=Path, required=True)
    experiment.add_argument("--fixture", type=Path, required=True)
    score = commands.add_parser("score")
    score.add_argument("--fixture", type=Path, required=True)
    score.add_argument("--cycle", type=int, required=True)
    score.add_argument("--answers", type=Path, required=True)
    score.add_argument("--model-digest", required=True)
    for name in ("evaluate", "evaluate-hf"):
        run = commands.add_parser(name)
        run.add_argument("--fixture", type=Path, required=True)
        run.add_argument("--cycle", type=int, required=True)
        run.add_argument("--model", required=True)
        run.add_argument("--max-tokens", type=int, default=128)
        run.add_argument("--context-length", type=int, default=2048)
        run.add_argument("--seed", type=int, default=0)
        run.add_argument("--record-truncations", action="store_true",
                         help="record output-limit failures as wrong answers; candidates with failures cannot pass")
        if name == "evaluate":
            run.add_argument("--endpoint", required=True)
            run.add_argument("--timeout", type=float, default=120)
        else:
            run.add_argument("--revision", required=True)
            run.add_argument("--adapter", type=Path)
            run.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
            run.add_argument("--precision", choices=("auto", "float32", "bfloat16"), default="auto")
    deployment = commands.add_parser("deployment")
    deployment.add_argument("--namespace-dir", type=Path, required=True)
    promote = commands.add_parser("promote")
    promote.add_argument("--cycle-dir", type=Path, required=True)
    promote.add_argument("--expected-generation", type=int, required=True)
    promote.add_argument("--keep-fast-memory", action="store_true",
                         help="preserve active fast-memory sleep-steer profile instead of resetting it")
    promote.add_argument("--ollama-host",
                         help="optional daemon URL to also notify POST /api/sleep/steer/reset")
    rollback = commands.add_parser("rollback")
    rollback.add_argument("--namespace-dir", type=Path, required=True)
    rollback.add_argument("--expected-generation", type=int, required=True)
    rollback.add_argument("--keep-fast-memory", action="store_true",
                          help="preserve active fast-memory sleep-steer profile instead of resetting it")
    rollback.add_argument("--ollama-host",
                          help="optional daemon URL to also notify POST /api/sleep/steer/reset")
    assess = commands.add_parser("assess")
    assess.add_argument("--cycle-dir", type=Path, required=True)
    assess.add_argument("--fixture", type=Path, required=True)
    assess.add_argument("--cycle", type=int, required=True)
    assess.add_argument("--new-group", required=True)
    for name in ("previous", "candidate", "exported"):
        assess.add_argument(f"--{name}", type=Path, required=True)
    gate = commands.add_parser("gate")
    for name in ("previous", "candidate", "exported"):
        gate.add_argument(f"--{name}", type=Path, required=True)
    gate.add_argument("--new-group", required=True)
    args = parser.parse_args()
    read = lambda p: json.loads(p.read_text())
    if args.command == "fixture":
        result = make_development_fixture() if args.profile == "development_v1" else make_fixture()
    elif args.command == "check-teacher":
        from training_sleep_inference import HFRunner
        from training_sleep_teacher import check_teacher
        batches = [b for b in read(args.fixture)["batches"] if b["batch"] == args.cycle]
        if len(batches) != 1:
            raise ValueError("fixture must contain exactly one selected training batch")
        runner = HFRunner(args.model, args.revision, adapter=args.adapter, device="cpu",
                          max_tokens=args.max_tokens, context_length=args.context_length, seed=args.seed)
        try:
            result = check_teacher(batches[0]["examples"], runner, teacher_context=args.teacher_context)
        finally:
            runner.close()
    elif args.command == "summarize":
        from training_sleep_experiment import summarize
        result = summarize(args.manifest, read(args.fixture))
    elif args.command == "compare-export":
        from training_sleep_parity import compare_export
        result = compare_export(fixture_items(read(args.fixture), args.cycle), read(args.candidate), read(args.exported))
    elif args.command == "score":
        result = score_answers(fixture_items(read(args.fixture), args.cycle), read(args.answers))
        result["model_digest"] = args.model_digest
    elif args.command == "deployment":
        from training_sleep_activation import checked_namespace, load_state
        result = load_state(checked_namespace(args.namespace_dir))
    elif args.command in ("promote", "rollback"):
        from training_sleep_activation import transition
        reset_fast_memory = not args.keep_fast_memory
        if args.command == "promote":
            directory = args.cycle_dir.resolve()
            result = transition(
                directory.parent,
                expected_generation=args.expected_generation,
                cycle_id=directory.name,
                reset_fast_memory=reset_fast_memory,
                ollama_host=args.ollama_host,
            )
        else:
            result = transition(
                args.namespace_dir,
                expected_generation=args.expected_generation,
                rollback=True,
                reset_fast_memory=reset_fast_memory,
                ollama_host=args.ollama_host,
            )
    elif args.command == "assess":
        from training_sleep_assessment import build_assessment, persist_assessment, read_json
        if args.new_group != f"batch-{args.cycle}":
            raise ValueError("assessment new_group must match the selected fixture cycle")
        items = fixture_items(read_json(args.fixture)[0], args.cycle)
        assessment = build_assessment(args.cycle_dir, items,
            read_json(args.previous)[0], read_json(args.candidate)[0], read_json(args.exported)[0],
            new_group=args.new_group)
        path = persist_assessment(args.cycle_dir, assessment)
        result = {"assessment_path": str(path), "status": assessment["status"], **assessment["gate"]}
    elif args.command in ("evaluate", "evaluate-hf"):
        from training_sleep_inference import HTTPRunner, HFRunner, evaluate
        items = fixture_items(read(args.fixture), args.cycle)
        settings = dict(max_tokens=args.max_tokens, context_length=args.context_length, seed=args.seed)
        if args.command == "evaluate":
            runner = HTTPRunner(args.endpoint, args.model, timeout=args.timeout, **settings)
        else:
            runner = HFRunner(args.model, args.revision, adapter=args.adapter, device=args.device, precision=args.precision, **settings)
        try:
            result = evaluate(items, runner, record_truncations=args.record_truncations)
        finally:
            runner.close()
    else:
        result = retention_gate(read(args.previous), read(args.candidate), read(args.exported), new_group=args.new_group)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 1 if result.get("passed") is False else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, ImportError, KeyError, TypeError) as exc:
        print(f"sleep lab: {exc}", file=sys.stderr)
        raise SystemExit(2)
