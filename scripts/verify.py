#!/usr/bin/env python3
"""Verify bundled tables and optionally resample aggregate profiles. No inputs beyond this folder."""
import argparse
import csv
import hashlib
import json
import math
import random
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V, B = "VideoUnmaskSwap", "ButtonUnmaskSwap"
F, T, A, S = "FrameSamp", "TSN", "Custom_anchored_motion", "AKS_CLIP"
METHODS = (F, T, A, S)
LABEL = {F: F, T: T, A: "Anchored Motion", S: "AKS-CLIP adapter"}
TASKS, K = (V, B), (8, 16)
COHORT = {"archived_matched": {V: 362, B: 559}, "all_eligible": {V: 595, B: 559}}
DE = tuple(f"e{x:02}" for x in range(1, 10))
VIEWS = ("orig", "e00", "e20", *DE)
TESTS = {"aligned": ("e20",), "detuned_mean": DE}
CLOCK = {"edited": "correct", "original": "original_clock_correct"}
SCOPE = {
    "README.md", "docs/METHODS.md", "docs/REPRODUCE.md", "docs/TIMING.md", "scripts/verify.py",
    "scripts/anchored_motion.py", "figures/s20-original-nbt.svg",
    "figures/button-unmask-swap.png", "figures/two-swap-schematic.gif", "figures/video-unmask-swap.png",
    "data/cohort_flow.csv", "data/main_counts.csv", "data/timing_counts.csv",
    "data/effects.csv", "data/main_pair_profiles.csv", "data/timing_effect_histogram.csv",
    "data/reader_checks.csv", "data/source_receipt.json",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def files_ok():
    seal = dict((line.split()[1], line.split()[0]) for
                line in (ROOT / "data/SHA256SUMS").read_text(encoding="ascii").splitlines())
    require(set(seal) == SCOPE, "unexpected SHA256SUMS membership")
    for file in SCOPE:
        require(hashlib.sha256((ROOT / file).read_bytes()).hexdigest() == seal[file],
                f"checksum mismatch: {file}")


def rows(name, fields, integers=(), decimals=()):
    with (ROOT / "data" / (name + ".csv")).open(newline="", encoding="utf-8") as src:
        reader = csv.DictReader(src)
        require(reader.fieldnames == fields.split(), f"{name}: wrong columns")
        output = []
        for row in reader:
            require(set(row) == set(reader.fieldnames) and None not in row.values(), f"{name}: malformed row")
            for field in integers:
                row[field] = int(row[field])
            for field in decimals:
                row[field] = float(row[field])
                require(math.isfinite(row[field]), f"{name}: nonfinite {field}")
            output.append(row)
        return output


def index(records, fields, expected):
    result = {}
    for row in records:
        key = tuple(row[f] for f in fields)
        require(key not in result, f"duplicate row {key}")
        result[key] = row
    require(set(result) == set(expected), f"unexpected or missing rows for {fields}")
    return result


def rate(correct, n):
    return 100 * correct / n


def approx(x, y, msg):
    require(math.isclose(x, y, abs_tol=1e-8, rel_tol=0), msg)


def valid_counts(n, correct, abstain, expected):
    require(n == expected and 0 <= correct <= n and 0 <= abstain <= n - correct, "invalid count or denominator")


def accuracy(main, k, method, cohort="archived_matched"):
    return sum(rate(main[cohort, t, k, method]["correct"], COHORT[cohort][t]) for t in TASKS) / 2


def check():
    flow = index(rows("cohort_flow", "task attempted planner_failed recorded label_ineligible eligible matched_primary eligible_outside_primary",
                      "attempted planner_failed recorded label_ineligible eligible matched_primary eligible_outside_primary".split()),
                 ("task",), [(V,), (B,)])
    for t, failures, rejected in ((V, 0, 5), (B, 16, 25)):
        r = flow[t,]
        n, primary = COHORT["all_eligible"][t], COHORT["archived_matched"][t]
        values = (600, failures, 600-failures, rejected, n, primary, n-primary)
        require(tuple(v for key, v in r.items() if key != "task") == values, "cohort flow")
        require(600-failures-rejected == n, "cohort accounting")

    main = index(rows("main_counts", "cohort task budget selector total correct abstain",
                      "budget total correct abstain".split()), ("cohort", "task", "budget", "selector"),
                 product(COHORT, TASKS, K, METHODS))
    for (h, t, k, s), r in main.items():
        valid_counts(r["total"], r["correct"], r["abstain"], COHORT[h][t])
        m = main["archived_matched", t, k, s]
        if h == "all_eligible":
            require(0 <= r["correct"]-m["correct"] <= r["total"]-m["total"], "matched cohort not nested")

    timing = index(rows("timing_counts", "condition budget selector total correct abstain original_clock_correct original_clock_abstain distinct_source_frames_total",
                        "budget total correct abstain original_clock_correct original_clock_abstain distinct_source_frames_total".split()),
                   ("condition", "budget", "selector"), product(VIEWS, K, METHODS))
    for (c, k, s), r in timing.items():
        valid_counts(r["total"], r["correct"], r["abstain"], 299)
        valid_counts(r["total"], r["original_clock_correct"], r["original_clock_abstain"], 299)
        require(299 <= r["distinct_source_frames_total"] <= 299*k, "distinct source frame constraint")
        if c == "orig":
            require(r["distinct_source_frames_total"] == 299*k and r["correct"] == r["original_clock_correct"]
                    and r["abstain"] == r["original_clock_abstain"], "untouched clock mismatch")

    expected = [("Main", k, "original", "anchored_minus_framesamp") for k in K] + [
        ("Timing", k, clock, contrast) for k, clock, contrast in product(K, CLOCK, TESTS)]
    effects = index(rows("effects", "study budget clock contrast task_episodes scene_clusters n_offsets base_pp comparison_pp estimate_pp low95_pp high95_pp gain loss tie bootstrap_reps",
                     "budget task_episodes scene_clusters n_offsets gain loss tie bootstrap_reps".split(),
                     "base_pp comparison_pp estimate_pp low95_pp high95_pp".split()),
                    ("study", "budget", "clock", "contrast"), expected)
    for key, e in effects.items():
        require(e["bootstrap_reps"] == 5000 and -200 <= e["low95_pp"] <= e["high95_pp"] <= 200, "archive interval metadata")
        approx(e["comparison_pp"]-e["base_pp"], e["estimate_pp"], f"effect arithmetic {key}")
        flags = (e["gain"], e["loss"], e["tie"])
        require(min(flags) >= 0 and sum(flags) == e["task_episodes"], f"sign counts {key}")

    profiles = defaultdict(dict)
    for r in rows("main_pair_profiles", "budget video_delta button_delta scene_count", ("budget", "scene_count")):
        k, n = r["budget"], r["scene_count"]
        deltas = (r["video_delta"], r["button_delta"])
        require(k in K and n > 0 and deltas != ("NA", "NA") and
                all(d in ("-1", "0", "1", "NA") for d in deltas), "invalid main profile")
        g = tuple(None if d == "NA" else int(d) for d in deltas)
        require(g not in profiles[k], "duplicate main profile")
        profiles[k][g] = n
    for k in K:
        e = effects["Main", k, "original", "anchored_minus_framesamp"]
        g = profiles[k]
        require((sum(g.values()), e["scene_clusters"], e["task_episodes"], e["n_offsets"]) ==
                (583, 583, 921, 0), "main denominators")
        d = []
        for j, t in enumerate(TASKS):
            n = sum(w for xy, w in g.items() if xy[j] is not None)
            require(n == COHORT["archived_matched"][t], "main task membership")
            count = sum(xy[j]*w for xy, w in g.items() if xy[j] is not None)
            require(count == main["archived_matched", t, k, A]["correct"]-main["archived_matched", t, k, F]["correct"],
                    "main pair profiles disagree with arm totals")
            d.append(rate(count, n))
        require(tuple(sum(w*xy.count(d) for xy, w in g.items()) for d in (1, -1, 0)) ==
                (e["gain"], e["loss"], e["tie"]), "main pair signs")
        approx(sum(d)/2, e["estimate_pp"], "main effect")
        approx(accuracy(main, k, F), e["base_pp"], "main FrameSamp")
        approx(accuracy(main, k, A), e["comparison_pp"], "main Anchored Motion")

    hist = defaultdict(dict)
    for r in rows("timing_effect_histogram", "budget clock contrast n_offsets delta_numerator scene_count",
                  "budget n_offsets delta_numerator scene_count".split()):
        k, clock, c = r["budget"], r["clock"], r["contrast"]
        d, n = r["delta_numerator"], r["scene_count"]
        require(k in K and clock in CLOCK and c in TESTS and r["n_offsets"] == len(TESTS[c]), "timing histogram key")
        require(abs(d) <= 2*r["n_offsets"] and n > 0 and d not in hist[k, clock, c], "invalid delta bin")
        hist[k, clock, c][d] = n
    for k, clock, c in product(K, CLOCK, TESTS):
        g = hist[k, clock, c]
        e = effects["Timing", k, clock, c]
        col = CLOCK[clock]
        contrast = TESTS[c]
        gaps = {view: timing[view, k, A][col]-timing[view, k, F][col] for view in VIEWS}
        require((sum(g.values()), e["scene_clusters"], e["task_episodes"], e["n_offsets"]) ==
                (299, 299, 299, len(contrast)), "timing denominators")
        signed = tuple(sum(n for d, n in g.items() if ((d>0)-(d<0)) == s) for s in (1,-1,0))
        require(signed == (e["gain"], e["loss"], e["tie"]), "timing histogram signs")
        d = sum(x*n for x, n in g.items())
        require(d == sum(gaps[v] for v in contrast) - len(contrast)*gaps["e00"], "timing histogram disagrees with arm totals")
        approx(rate(gaps["e00"], 299), e["base_pp"], "timing E00 gap")
        approx(rate(sum(gaps[v] for v in contrast), 299*len(contrast)), e["comparison_pp"], "timing treated gap")
        approx(rate(d, 299*len(contrast)), e["estimate_pp"], "timing interaction")

    rdexpected = [("OC-SORT", "archived_matched", *p) for p in product(TASKS, K, METHODS)]
    rdexpected += [("OC-SORT", "dense_gate", t, 0, "Dense") for t in TASKS]
    rdexpected += [("SmolVLM2-500M", "fixed_pilot", *p) for p in product(TASKS, K, METHODS)]
    rdexpected += [("SmolVLM2-500M", "fixed_pilot", t, 0, "QueryOnly") for t in TASKS]
    rd = index(rows("reader_checks", "reader scope task budget selector total correct abstain uniform_chance_pct reference reference_correct",
                    "budget total correct abstain reference_correct".split(), ("uniform_chance_pct",)),
               ("reader", "scope", "task", "budget", "selector"), rdexpected)
    for (a, panel, t, k, m), r in rd.items():
        n = 80 if panel == "dense_gate" else 30 if panel == "fixed_pilot" else COHORT["archived_matched"][t]
        valid_counts(r["total"], r["correct"], r["abstain"], n)
        require(0 < r["uniform_chance_pct"] < 100 and 0 <= r["reference_correct"] <= n, "reader comparator")
        if panel == "fixed_pilot":
            require(r["reference"] == "query-only" and r["reference_correct"] == rd[a, panel, t, 0, "QueryOnly"]["correct"],
                    "pilot query reference")
        else:
            require(r["reference"] == "cue-only", "tracker comparator")

    receipt = json.loads((ROOT / "data/source_receipt.json").read_text())
    require(receipt["private_crosscheck"]["supplied_csv_records_checked"] == 32 and
            receipt["private_crosscheck"]["source_paired_estimands_checked"] == len(effects), "private receipt structure")
    return main, timing, effects, profiles, hist


def print_tables(main, timing, effects):
    print("Original NBT, matched cohort; task-balanced")
    for m in METHODS:
        print(f"{LABEL[m]:20} {accuracy(main, 8, m):6.2f}% / {accuracy(main, 16, m):6.2f}%")
    print("Paired contrasts, percentage points (archived pointwise 95% interval)")
    for (study, budget, clock, name), e in effects.items():
        print(f"{study:6} K{budget:<2} {clock:8} {name:26} {e['estimate_pp']:+.2f} "
              f"[{e['low95_pp']:+.2f}, {e['high95_pp']:+.2f}]")


def quantile(sorted_data, p):
    q = p*(len(sorted_data)-1)
    i = int(q)
    return sorted_data[i] + (q-i)*(sorted_data[min(i+1, len(sorted_data)-1)]-sorted_data[i])


def resample(effects, profiles, hist, reps, seed=512607):
    print(f"Independent bootstrap from aggregate profiles ({reps} draws; endpoints can differ by Monte Carlo error)")
    rng = random.Random(seed)
    for key, e in effects.items():
        study, k, clock, label = key
        vals = []
        if study == "Main":
            g = profiles[k]
            population = list(g)
            weights = list(g.values())
            n = sum(weights)
            # Each sampled profile carries both task outcomes when present.
            for _ in range(reps):
                sv = sb = nv = nb = 0
                for v, b in rng.choices(population, weights=weights, k=n):
                    if v is not None:
                        sv += v
                        nv += 1
                    if b is not None:
                        sb += b
                        nb += 1
                if nv and nb:
                    vals.append(50*(sv/nv + sb/nb))
        else:
            g = hist[k, clock, label]
            n = sum(g.values())
            population = list(g)
            weights = list(g.values())
            denom = n*len(TESTS[label])
            for _ in range(reps):
                vals.append(rate(sum(rng.choices(population, weights=weights, k=n)), denom))
        require(len(vals) >= 0.95*reps, "insufficient resamples")
        vals.sort()
        lo, hi = quantile(vals, 0.025), quantile(vals, 0.975)
        print(f"{study:6} K{k:<2} {clock:8} {label:26} [{lo:+.2f}, {hi:+.2f}]")


def markdown_ok(main, timing, effects):
    text = (ROOT / "README.md").read_text()
    for m in METHODS:
        rates = [rate(main["archived_matched", t, k, m]["correct"], COHORT["archived_matched"][t])
                 for k in K for t in TASKS]
        expected = [rates[0],rates[1],accuracy(main,8,m),rates[2],rates[3],accuracy(main,16,m)]
        line = "| " + " | ".join([LABEL[m], *(f"{v:.2f}" for v in expected)]) + " |"
        require(line in text, f"README table mismatch: {m}")
    text = (ROOT / "docs/TIMING.md").read_text()
    for k, m in product(K, METHODS):
        levels = [timing[c, k, m]["correct"]/299*100 for c in ("e00","e20")]
        line = f"| {k} | {LABEL[m]} | {levels[0]:.2f} | {levels[1]:.2f} |"
        require(line in text, f"timing levels mismatch: {k} {m}")
    for k, contrast in product(K, TESTS):
        e, o = [effects["Timing",k,clock,contrast] for clock in ("edited","original")]
        fmt = lambda q: f'{q["estimate_pp"]:+.2f} [{q["low95_pp"]:+.2f}, {q["high95_pp"]:+.2f}]'
        line = f"| {k} | {contrast} | {e['base_pp']:+.2f} | {e['comparison_pp']:+.2f} | {fmt(e)} | {fmt(o)} |"
        require(line in text, f"timing effect table mismatch: {k} {contrast}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--tables", action="store_true")
    cli.add_argument("--rebootstrap", metavar="DRAWS", type=int, choices=(1000,5000,10000), help="optional independent approximate interval check")
    cli.add_argument('--seed', type=int, default=512607, help='random seed for aggregate resampling only')
    args = cli.parse_args()
    try:
        files_ok()
        m, t, e, p, h = check()
        markdown_ok(m, t, e)
        print(f"PASS: {len(m)} main totals, {len(t)} timing totals, {len(e)} paired contrasts, 36 reader checks; file digests match.")
        if args.tables:
            print_tables(m, t, e)
        if args.rebootstrap:
            resample(e, p, h, args.rebootstrap, args.seed)
    except (ValueError, KeyError, OSError, csv.Error) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
