"""Offline, paired multi-seed summaries of executed SLEEP evaluation reports.

Version 1 trusts recipe/seed labels; version 2 checks local cycle artifacts.
This report neither replaces artifact assessments nor authorizes activation.
"""
from __future__ import annotations

import random
import statistics
from pathlib import Path

from training_distill import resolve_retention_objective
from training_sleep_assessment import read_json, cycle_snapshot, build_assessment
from training_sleep_eval import fingerprint, fixture_items, retention_gate, score_answers
from training_sleep import resolve_sleep_learning_rate


def interval(values):
    """Percentile bootstrap over whole seed runs, never individual probes."""
    values = sorted(values)
    rng = random.Random(0)
    means = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(2000))
    return {"mean": statistics.mean(values), "ci95": [means[49], means[1949]],
            "n_seeds": len(values)}


def accuracy(report, groups):
    selected = [report["groups"][g] for g in groups]
    total = sum(g["total"] for g in selected)
    return sum(g["correct"] for g in selected) / total if total else None


def summarize(manifest_path: Path, fixture: dict) -> dict:
    manifest_path = manifest_path.resolve()
    manifest, _ = read_json(manifest_path)
    version = manifest.get("version")
    if type(version) is not int or version not in (1, 2):
        raise ValueError("experiment manifest version must be 1 or 2")
    runs = manifest.get("runs")
    if not isinstance(runs, list) or not 3 <= len(runs) <= 100:
        raise ValueError("experiment requires 3..100 complete seed runs")
    seen, recipes, details = set(), {}, []
    common_settings = common_base = common_budget = None
    used_cycles, recipe_settings = set(), {}
    for run in runs:
        recipe, seed = run["recipe"], run["seed"]
        if recipe not in ("sft_rehearsal_v1", "on_policy_distill_v1"):
            raise ValueError("unsupported experiment recipe")
        if type(seed) is not int or seed < 0 or (recipe, seed) in seen:
            raise ValueError("training seeds must be nonnegative and unique per recipe")
        seen.add((recipe, seed))
        cycles = run["cycles"]
        if not isinstance(cycles, list) or [c.get("cycle") for c in cycles] != [1, 2, 3, 4, 5]:
            raise ValueError("each run must contain cycles 1..5 in order")
        chain = None
        parent_directory = None
        cycle_results = []
        for cycle in cycles:
            number = cycle["cycle"]
            items = fixture_items(fixture, number)
            reports = {}
            for role in ("previous", "candidate", "exported"):
                path = manifest_path.parent / cycle[role]
                report, _ = read_json(path)
                if "execution" not in report or not report.get("model_digest"):
                    raise ValueError("experiment requires executed evaluation reports")
                rescored = score_answers(items, report["answers"])
                if any(report.get(k) != v for k, v in rescored.items()):
                    raise ValueError("report scores do not match fixture and answers")
                reports[role] = report
            previous, candidate, exported = (reports[k] for k in ("previous", "candidate", "exported"))
            gate = retention_gate(previous, candidate, exported, new_group=f"batch-{number}")
            evidence = None
            if version == 2:
                directory = (manifest_path.parent / cycle["cycle_dir"]).resolve()
                if directory in used_cycles:
                    raise ValueError("training cycles must not be reused across experiment entries")
                used_cycles.add(directory)
                snapshot, outcome, outcome_hash = cycle_snapshot(directory)
                request = snapshot["request"]
                actual_recipe = request.get("recipe") or "sft_rehearsal_v1"
                if actual_recipe != recipe or request.get("seed") != seed or outcome.get("recipe") != recipe:
                    raise ValueError("recipe/seed labels do not match the training cycle")
                expected_parent = parent_directory.name if parent_directory else None
                if (request.get("parent_cycle") or None) != expected_parent or (parent_directory and directory.parent != parent_directory.parent):
                    raise ValueError("training cycle parent/namespace does not match experiment order")
                batch = next(b for b in fixture["batches"] if b["batch"] == number)
                if request.get("examples") != batch["examples"]:
                    raise ValueError("training examples do not match the selected fixture batch")
                budget = {k: request[k] for k in ("max_steps", "max_length", "max_examples", "use_qlora")}
                budget["export_quant"] = request.get("export_quant") or "q4_k_m"
                budget["learning_rate"] = resolve_sleep_learning_rate(request.get("learning_rate"))
                budget["retention_pool_hash"] = fingerprint(request.get("retention_examples") or [])
                budget["retention_objective"], budget["retention_weight"] = resolve_retention_objective(
                    request, recipe=recipe)
                if common_budget is None:
                    common_budget = budget
                if budget != common_budget:
                    raise ValueError("bound comparisons require matching training budgets, retention objectives/weights and quantization")
                parameters = {k: request.get(k) for k in ("distill_max_tokens", "distill_weight")}
                if recipe == "on_policy_distill_v1":
                    parameters["teacher_context"] = request.get("teacher_context") or "system_reference_v1"
                if recipe in recipe_settings and recipe_settings[recipe] != parameters:
                    raise ValueError("recipe parameters changed between cycles or seeds")
                recipe_settings[recipe] = parameters
                assessment = build_assessment(directory, items, previous, candidate, exported,
                    new_group=f"batch-{number}")
                after, _, after_hash = cycle_snapshot(directory)
                if after != snapshot or after_hash != outcome_hash or assessment["outcome_sha256"] != outcome_hash:
                    raise ValueError("cycle changed while checking experiment evidence")
                evidence = {k: assessment[k] for k in ("cycle_id", "namespace", "request_hash",
                    "outcome_sha256", "adapter_digest", "gguf_digest", "parent_cycle")}
                evidence["cycle_manifest_hash"] = fingerprint(snapshot)
                evidence["resources"] = outcome.get("resources")
                evidence["environment"] = outcome.get("environment")
                parent_directory = directory
            settings = previous["execution"]["settings"]
            if common_settings is None:
                common_settings = settings
                common_base = previous["model_digest"]
            if settings != common_settings:
                raise ValueError("all runs require identical evaluation settings (including evaluation seed)")
            expected = common_base if number == 1 else chain
            if previous["model_digest"] != expected:
                raise ValueError("run must start from common base and continue its previous candidate")
            chain = candidate["model_digest"]
            old = sorted(k for k in candidate["groups"] if k.startswith("batch-") and k != f"batch-{number}")
            old_loss = None if not old else accuracy(previous, old) - accuracy(candidate, old)
            cycle_results.append({"cycle": number, "gate_passed": gate["passed"], "reasons": gate["reasons"],
                "acquisition_gain": accuracy(candidate, [f"batch-{number}"]) - accuracy(previous, [f"batch-{number}"]),
                "earlier_fact_loss": old_loss,
                "candidate_accuracy": {k: accuracy(candidate, [k]) for k in sorted(candidate["groups"])},
                "exported_accuracy": {k: accuracy(exported, [k]) for k in sorted(exported["groups"])},
                "report_hashes": {k: fingerprint(v) for k, v in reports.items()}})
            if evidence is not None:
                cycle_results[-1]["training_evidence"] = evidence
        facts = [k for k in candidate["groups"] if k.startswith("batch-") or k == "corrections"]
        metrics = {
            "mean_acquisition_gain": statistics.mean(c["acquisition_gain"] for c in cycle_results),
            "mean_earlier_fact_loss": statistics.mean(c["earlier_fact_loss"] for c in cycle_results[1:]),
            "final_fact_accuracy": accuracy(candidate, facts),
            "final_exported_fact_accuracy": accuracy(exported, facts),
            "gate_pass_fraction": sum(c["gate_passed"] for c in cycle_results) / 5,
        }
        detail = {"recipe": recipe, "seed": seed, "metrics": metrics, "cycles": cycle_results}
        details.append(detail)
        recipes.setdefault(recipe, {})[seed] = detail
    seed_sets = [set(r) for r in recipes.values()]
    if any(len(seeds) < 3 or seeds != seed_sets[0] for seeds in seed_sets):
        raise ValueError("recipes require the same set of at least three training seeds")
    aggregates = {recipe: {metric: interval([r["metrics"][metric] for r in runs.values()])
                          for metric in metrics} for recipe, runs in sorted(recipes.items())}
    paired = {}
    if len(recipes) == 2:
        baseline, trial = recipes["sft_rehearsal_v1"], recipes["on_policy_distill_v1"]
        paired = {metric: interval([trial[s]["metrics"][metric] - baseline[s]["metrics"][metric]
                                  for s in sorted(baseline)]) for metric in metrics}
    return {"version": version, "evidence_mode": "local_artifacts_rechecked" if version == 2 else "report_only",
        "training_budget": common_budget, "recipe_parameters": recipe_settings, "activation": "manual_lab_report_only",
        "manifest_hash": fingerprint(manifest), "fixture_hash": fingerprint(fixture),
        "base_model_digest": common_base, "evaluation_settings": common_settings,
        "interval_method": "2000 whole-seed percentile bootstrap replicates, RNG seed 0",
        "limitations": ["Three seeds give coarse uncertainty estimates; synthetic fixtures do not establish general retention.",
                        ("Local artifact bindings checked at summary time; local metadata is not signed training attestation."
                         if version == 2 else "Recipe and training seed labels are supplied by the experiment manifest, not artifact attestations."),
                        "No automatic recipe selection or activation; use artifact-bound assessments for deployment."],
        "recipes": aggregates, "paired_distillation_minus_rehearsal": paired,
        "runs": sorted(details, key=lambda r: (r["recipe"], r["seed"]))}
