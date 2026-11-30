"""Generate tiny synthetic episodes and exercise the SDK without study assets or ML dependencies."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from robot_memory import Answer, Config, Memory, Query, Registry, SensorSample


class FixtureReader:
    def retrieve(self, q, snapshot):
        w = snapshot.raw()
        if w.status != "complete":
            return Answer("unavailable")
        if not w.samples or w.samples[-1].topic != "/fixture/query":
            return Answer("unknown", origin="fixture")
        history = w.samples[:-1]
        cup = (sum(x.payload["value"] for x in history) + w.samples[-1].payload["offset"]) % 3
        return Answer("ok", cup, tuple(x.id for x in w.samples), "fixture")


def run(seed, fmt):
    record = []
    for k in (8, 16):
        values = [hashlib.sha256(f"fixture-v1:{seed}:{i}".encode()).digest()[0] % 3 for i in range(24)]
        indices = [i * 23 // (k - 1) for i in range(k)]
        offset = hashlib.sha256(f"fixture-offset-v1:{seed}".encode()).digest()[0] % 3
        registry = Registry().register("retriever", "fixture", FixtureReader)
        with TemporaryDirectory() as p, Memory(Config(Path(p), writer="off", retriever="fixture",
                topics=("/fixture/camera", "/fixture/query"), evidence_format=fmt), registry) as m:
            for i, slot in enumerate(indices, 1):
                m.capture(SensorSample("fixture", i, i, "/fixture/camera", {"value": values[slot]}))
            m.capture(SensorSample("fixture", k+1, k+1, "/fixture/query", {"offset": offset}))
            m.flush()
            early = m.client().recall(Query("fixture", "cup", "choice", k, k, deadline_ms=2000))
            ans = m.client().recall(Query("fixture", "cup", "choice", k+1, k+1, deadline_ms=2000))
            expected = (sum(values[x] for x in indices) + offset) % 3
            if early.status != "unknown" or ans.status != "ok" or ans.value != expected or len(ans.evidence) != k+1:
                raise RuntimeError(f"fixture causality or evidence failed at K={k}")
            record.append(dict(K=k, choice=ans.value, indices=indices, evidence=ans.evidence))
    return {"kind": "synthetic plumbing test, not experimental evidence",
            "seed": seed, "format": fmt, "cases": record}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--format", choices=("jsonl", "mcap"), default="jsonl")
    args = parser.parse_args()
    print(json.dumps(run(args.seed, args.format), sort_keys=True))
