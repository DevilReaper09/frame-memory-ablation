"""Verify fresh SDK decisions against the independently stored frozen reference rows."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

METHODS = {"FrameSamp", "TSN", "Custom_anchored_motion", "AKS_CLIP"}
ALIASES = {"motion_exact": "Custom_anchored_motion", "AKS_CLIP_released_selector_depthcap": "AKS_CLIP"}
PINS = {"main": "98048c2840678a8fe2d6dd9dfbd5995ee1447f7a7c6ccdc174da79bd02d7f166",
        "timing": "70bce4cd94f747bf5f811418a1046e61589cf135afd91f1e91e9e7c1f3527d5d"}


def reference(path):
    out = {}
    for group in ("main", "timing"):
        p = path / f"{group}_rows.jsonl.gz"
        if hashlib.sha256(p.read_bytes()).hexdigest() != PINS[group]:
            raise ValueError(f"reference checksum mismatch: {group}")
        with gzip.open(p, "rt") as f:
            for line in f:
                r = json.loads(line)
                method = ALIASES.get(r["method"], r["method"])
                if method not in METHODS or r["draw"] != 0 or r["K"] not in (8,16):
                    continue
                if group == "main":
                    if not r["k16_common"]:
                        continue
                    cond = "orig"
                    clock = [("source", "learned_choice")]
                elif r["condition"] == "orig" or r["panel"] not in ("K8", "K16"):
                    continue
                else:
                    cond = r["condition"]
                    clock = [("edited", "learned_choice"), ("source", "learned_original_clock_choice")]
                for c, col in clock:
                    k = (r["task"], r["seed"], r["K"], method, cond, c)
                    if k in out:
                        raise ValueError(f"duplicate {k}")
                    out[k] = (r[col], r["label"], r["indices"], r.get("source_indices", r["indices"]))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--partial", action="store_true", help="allow an unfinished or subset run")
    a = p.parse_args()
    ref = reference(a.reference)
    seen, counts, mismatch = set(), Counter(), []
    arms = ("task", "seed", "K", "method", "condition", "clock")
    with (a.run / "decisions.jsonl").open() as f:
        for line in f:
            if not line.endswith("\n") and a.partial:
                break
            r = json.loads(line)
            k = tuple(r[x] for x in arms)
            if k in seen:
                raise ValueError(f"duplicate result: {k}")
            seen.add(k)
            counts[r["condition"] + ":" + r["clock"]] += 1
            if ref[k] != tuple(r[x] for x in ("choice", "truth", "indices", "source_indices")):
                mismatch.append(k)
            if r["cited_samples"] != (r["K"] + 1 if r["choice"] >= 0 else 0):
                raise ValueError(f"incorrect evidence count: {k}")
    if not a.partial:
        summary = json.loads((a.run / "summary.json").read_text())
        wanted = {k for k in ref if k[4] in summary["conditions"]}
        if wanted != seen:
            raise ValueError(f"incomplete cohort: {len(wanted-seen)} missing / {len(seen-wanted)} extra")
    print(json.dumps({"compared": len(seen), "counts": dict(counts), "mismatch": len(mismatch),
                      "first_mismatches": mismatch[:10]}, indent=2))
    if mismatch or not seen:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
