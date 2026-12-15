"""Manifest-driven point replay using the fixed horizon-specialist prototype.

Use --dryrun-test4 to exercise adapters on previously examined development data.
An actual final-cohort manifest must name its completed input artifacts, five
seeds and resolved provenance. This module does not select or fit base models.
"""
import argparse
from contextlib import contextmanager
import hashlib
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

import agentload_compact as six
import agentload_horizon_specialists as prototype
import agentload_v4 as v4
import analyse_confirm5 as ac
import comparators
import lgbm_correction_check as lc
import refit_lgbm_report as ref
import screen_v5 as sc
import treecap_report as tc
import week_models as wm
import local_week_models as lm
import metrics as mt
import cost_measures as cm
from screen_v5_round2 import residual

ROOT = sc.ROOT


def verify_frozen_sources():
    hashes = json.loads((ROOT / "results/v19_horizon_specialists/point_source_hashes.json").read_text())
    for entry in (ROOT / "results/v9_confirm/FREEZE_SHA256.txt").read_text().splitlines():
        if " *" in entry:
            digest, name = entry.split(" *", 1)
            hashes[name] = digest
    bad = [name for name, digest in hashes.items()
           if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest]
    if bad:
        raise ValueError(f"Frozen source files changed: {bad}")
    return len(hashes)


@contextmanager
def locations(manifest):
    """Adapt the existing readers in memory and restore every setting on exit."""
    old_source, old_refit, old_treecap = ref.source, ref.OUT, tc.OUT
    old_origins = tc.key_origin.copy()
    entries = {p["name"]: p for p in manifest["periods"]}

    def source(_test, period):
        entry = entries[period]
        return ROOT / entry["records"], entry["refit_set"], entry["origin"]

    ref.source = source
    ref.OUT = ROOT / manifest["refit_root"]
    tc.OUT = ROOT / manifest["treecap_root"]
    try:
        yield
    finally:
        ref.source, ref.OUT, tc.OUT = old_source, old_refit, old_treecap
        tc.key_origin.clear()
        tc.key_origin.update(old_origins)


def load_cases(manifest):
    cases = {}
    files = {d: tuple(spec) for d, spec in manifest["files"].items()}
    for entry in manifest["periods"]:
        records = ROOT / entry["records"]
        loaded = v4.load(records, files, records / "chronos", records / "extra",
                         seeds=manifest["seeds"], origins=(entry["origin"],))
        for (dataset, horizon, _origin, seed), case in loaded.items():
            key = (dataset, horizon, entry["name"], seed)
            assert key not in cases
            cases[key] = dict(case, X=dict(case["X"]), key=key)
    expected = len(files) * 3 * len(manifest["periods"]) * len(manifest["seeds"])
    assert len(cases) == expected, (len(cases), expected)
    return cases


def predictions(manifest, cases):
    current = six.forecast(cases)[1]
    with locations(manifest):
        low_cap = lc.versions("manifest", cases)
        high_cap = tc.new_versions("manifest", cases, low_cap)
    entries = {p["name"]: p for p in manifest["periods"]}
    for key, case in cases.items():
        dataset, horizon, period, _ = key
        entry = entries[period]
        if horizon == 24:
            case["X"]["day_anchor"] = low_cap["refit, raw"][key]
        if horizon == 168:
            suffix = entry["origin"] or "_later"
            for feature, root, variant in (("week_global", manifest["global_root"], "direct"),
                                           ("week_local", manifest["local_root"], "local")):
                path = ROOT / root / entry["refit_set"] / f"{dataset}_168{suffix}_{variant}.csv"
                frame = pd.read_csv(path, parse_dates=["timestamp"]).rename(columns={"prediction": "pred_lgbm"})
                value = current[key].copy()
                test = case["test"]
                value[test] = tc.series_values(frame, case, test) / case["scale"][test]
                case["X"][feature] = value
    candidate = prototype.forecast(cases)[1]
    references = {"frozen AgentLoad": current, **high_cap}
    references.update({name + " + correction": {k: residual(cases[k], p) for k, p in values.items()}
                       for name, values in high_cap.items()})
    references.update({"original panel / " + name: values
                       for name, values in comparators.build(cases, six.POOL).items()})
    return candidate, references


def summarise(cases, candidate, references):
    mine = sc.blocks({k: sc.nmae(cases[k], p) for k, p in candidate.items()})
    rows, blocks = [], []
    for name, values in references.items():
        other = sc.blocks({k: sc.nmae(cases[k], p) for k, p in values.items()})
        ratio = mine / other
        assert np.isfinite(ratio).all() and (ratio > 0).all()
        for horizon in sc.HORIZONS:
            by_horizon = ratio.xs(horizon, level="horizon")
            for source in ("all", *sorted({k[0] for k in cases})):
                subset = by_horizon if source == "all" else by_horizon.xs(source, level="dataset")
                rows.append(dict(against=name, horizon=horizon, source=source,
                                 change_pct=float(100 * np.expm1(np.log(subset).mean()))))
        for key, value in ratio.items():
            blocks.append(dict(against=name, dataset=key[0], horizon=key[1], period=key[2],
                               candidate_nmae=float(mine[key]), reference_nmae=float(other[key]), ratio=float(value)))
    return pd.DataFrame(rows), pd.DataFrame(blocks)


def test4_manifest():
    records, files = wm.RECORD_SETS["test4"]
    return dict(status="development adapter check", development_only=True, seeds=[7],
                files={"EUR": files["EUR"]},
                periods=[dict(name="p1", records=str(records.relative_to(ROOT)), refit_set="test4", origin="_earlier")],
                refit_root="results/v10_refit_lgbm", treecap_root="results/v11_treecap",
                global_root=str(wm.OUT.relative_to(ROOT)), local_root=str(lm.OUT.relative_to(ROOT)))


def secondary_results(manifest, cases, candidate, references, output):
    methods = {"prototype": candidate, **references}
    blocks = mt.table(cases, methods, manifest["files"], intervals=v4.intervals)
    blocks.to_csv(output / "metric_blocks.csv")
    levels, changes = mt.summarise(blocks, "prototype", (*mt.POINT, "winkler", "pinball"))
    levels.to_csv(output / "metric_levels.csv")
    changes.to_csv(output / "metric_changes.csv", index=False)
    costs = cm.table(cases, methods, v4.intervals)
    costs.to_csv(output / "cost_blocks.csv")
    cm.changes(costs, reference="prototype").to_csv(output / "cost_changes.csv", index=False)
    qualification = dict(development_only=manifest.get("development_only", False), settings_changed=False,
                         prototype_interval_initialization="24h: half original/raw-anchor calibration forecasts; 168h: original calibration forecasts; matured prototype errors thereafter",
                         actual_publication_delays_known=False,
                         nonfinite_metric_cells=int((~np.isfinite(blocks.to_numpy())).sum()),
                         nonfinite_cost_cells=int((~np.isfinite(costs.to_numpy())).sum()),
                         secondary_metrics_used_for_model_selection=False)
    (output / "secondary_qualification.json").write_text(json.dumps(qualification, indent=2))


def save_issued_predictions(cases, candidate, output):
    with gzip.open(output / "prototype_forecasts.csv.gz", "wt", encoding="utf-8", newline="") as stream:
        first = True
        for (dataset, horizon, period, seed), case in sorted(cases.items()):
            test = case["test"]
            frame = pd.DataFrame(dict(dataset=dataset, horizon=horizon, period=period, seed=seed,
                                      issue_hour=case["issue"][test], target_hour=case["target"][test],
                                      series=case["series"][test], scale=case["scale"][test],
                                      target_normalized=case["y"][test],
                                      prediction_normalized=candidate[(dataset, horizon, period, seed)][test]))
            frame.to_csv(stream, index=False, header=first)
            first = False


def run(manifest, output, secondary=False):
    checked = verify_frozen_sources()
    development = manifest.get("development_only", False)
    if not development:
        if not manifest.get("external_use_provenance_resolved", False):
            raise ValueError("Final-cohort provenance is unresolved")
        if manifest["seeds"] != ac.SEEDS or set(manifest["files"]) != {"AUS", "UCI", "EUR"}:
            raise ValueError("Final test must use the fixed five seeds and all three sources")
        if len(manifest["periods"]) != 4:
            raise ValueError("Final test must contain the four fixed periods")
    cases = load_cases(manifest)
    print(f"Loaded {len(cases)} cases", flush=True)
    candidate, references = predictions(manifest, cases)
    assert verify_frozen_sources() == checked
    table, blocks = summarise(cases, candidate, references)
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "comparisons.csv", index=False)
    blocks.to_csv(output / "blocks.csv", index=False)
    save_issued_predictions(cases, candidate, output)
    if secondary:
        secondary_results(manifest, cases, candidate, references, output)
    if manifest["seeds"] == ac.SEEDS:
        cells = []
        for name, forecasts in references.items():
            cells.extend(dict(against=name, **cell) for cell in ac.dm_cells(
                cases, candidate, forecasts, [p["name"] for p in manifest["periods"]], manifest["files"]))
        pd.DataFrame(cells).to_csv(output / "dm.csv", index=False)
    benchmarks = table[(table.source == "all") & (table.against != "frozen AgentLoad")]
    result = dict(development_only=development, cases=len(cases), seeds=manifest["seeds"],
                  frozen_files_verified=checked,
                  all_three_leads_lower_than_every_benchmark=bool((benchmarks.change_pct < 0).all()),
                  final_confirmation=not development,
                  secondary_metrics_reported=secondary,
                  scope="Aggregate nMAE; source cells and significance reported separately")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (output / "decision.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)
    return cases, candidate, references


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--manifest", type=Path)
    group.add_argument("--dryrun-test4", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--secondary", action="store_true")
    args = parser.parse_args()
    if args.dryrun_test4:
        manifest = test4_manifest()
        output = args.output or ROOT / "results/v19_horizon_specialists/adapter_check"
        cases, candidate, references = run(manifest, output, secondary=args.secondary)
        key = ("EUR", 24, "p1", 7)
        test = cases[key]["test"]
        saved = pd.read_csv(ROOT / "results/v18_day_screen/test4/EUR_24_p1_7.csv")
        expected = (references["frozen AgentLoad"][key][test] + saved.prediction.to_numpy()) / 2
        difference = float(np.max(np.abs(expected - candidate[key][test])))
        assert difference < 1e-12
        assert np.array_equal(candidate[("EUR", 1, "p1", 7)], references["frozen AgentLoad"][("EUR", 1, "p1", 7)])
        week_key = ("EUR", 168, "p1", 7)
        week_case = cases[week_key]
        expected_week = (references["frozen AgentLoad"][week_key] / 2
                         + week_case["X"]["week_global"] / 4 + week_case["X"]["week_local"] / 4)
        week_difference = float(np.max(np.abs(expected_week - candidate[week_key])))
        assert week_difference < 1e-12
        original_readers = tc.new_versions("test4", cases, lc.versions("test4", cases))
        reference_difference = 0.
        for name, forecasts in original_readers.items():
            for corrected in (False, True):
                label = name + (" + correction" if corrected else "")
                for key, values in forecasts.items():
                    expected_reference = residual(cases[key], values) if corrected else values
                    reference_difference = max(reference_difference, float(np.max(np.abs(
                        expected_reference - references[label][key]))))
        assert reference_difference < 1e-12
        (output / "verification.json").write_text(json.dumps(dict(passed=True, day_max_difference=difference,
                                                                    week_max_difference=week_difference,
                                                                    eight_references_max_difference=reference_difference,
                                                                    original_1h_equal=True), indent=2))
        print(f"Adapter matches saved development day forecasts: {difference:.3g}", flush=True)
    else:
        if args.output is None:
            parser.error("--output is required with --manifest")
        run(json.loads(args.manifest.read_text()), args.output, secondary=args.secondary)
