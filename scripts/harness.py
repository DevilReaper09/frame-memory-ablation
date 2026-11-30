#!/usr/bin/env python3
"""Run frame-budget ablations through the pinned mem-ros Python SDK (offline)."""
import argparse
import base64
from collections import Counter
import gzip
import hashlib
import io
import json
import platform
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
SDK = "5eb7a69f53fd23eec78c3736755e5578be8617e8"
TASKS = ("VideoUnmaskSwap", "ButtonUnmaskSwap")
TOPICS = ("/s20/history", "/s20/query")
PRED = "hidden_cup"


def dump(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write("\n")


def seed_plan(seed, per_task, roster):
    """Rank numeric scene seeds by SHA-256, selecting the same scenes across both tasks."""
    both = sorted(set.intersection(*[
        {int(r["seed"]) for r in roster if r["task"] == t and r.get("k16_common")
         and r["status"] == "included"} for t in TASKS
    ]))
    if not 1 <= per_task <= len(both):
        raise ValueError(f"per-task count must be in 1..{len(both)} paired scenes")
    rank = lambda s: (hashlib.sha256(f"s20-seed-plan-v1:{seed}:{s}".encode()).digest(), s)
    selected = sorted(sorted(both, key=rank)[:per_task])
    return {"schema": "s20.seed-plan.v1", "kind": "frozen paired subset",
            "evaluation_seed": seed, "scene_seeds": selected, "per_task": per_task,
            "tasks": list(TASKS), "roster_sha256": hashlib.sha256(
                json.dumps(both, separators=(",", ":")).encode()).hexdigest()}


class NBTRetriever:
    """Read only K committed observations and the separate query via Snapshot.resolve."""
    def __init__(self, ids, frames, query_clock, models):
        self.ids = ids
        # Reader gets clocks, not the captured pixels. Resolve supplies the pixels.
        self.clocks = frames
        self.query_clock = query_clock
        self.models = models

    def retrieve(self, q, snap):
        import numpy as np
        import torch
        from robot_memory import Answer
        import detectors as d
        import reader
        origin = "s20_nbt"
        if q.predicate != PRED:
            return Answer("unknown", origin=origin)
        w = snap.resolve(self.ids)
        if w.status != "complete" or tuple(s.id for s in w.samples) != self.ids:
            return Answer("unavailable", origin=origin, detail="missing sealed frame evidence")
        history, query = w.samples[:-1], w.samples[-1]
        if query.topic != TOPICS[1] or any(s.topic != TOPICS[0] for s in history):
            return Answer("unavailable", origin=origin, detail="bad episode roles")
        def frame(s):
            raw = base64.b64decode(s.payload["rgb"], validate=True)
            if hashlib.sha256(raw).hexdigest() != s.payload["sha256"]:
                raise ValueError("frame checksum mismatch")
            return np.frombuffer(raw, dtype=np.uint8).reshape(64, 64, 3)
        white, col = {}, {}
        for t, s in zip(self.clocks, history, strict=True):
            rgb = frame(s)
            white[t], col[t] = d.whites(rgb), d.colour_blob(rgb, query.payload["goal"])
        movie = range(self.query_clock)
        e = {"stream": movie, "white": white, "col": col, "cands": d.whites(frame(query)),
             "label": 0}  # placeholder needed by unchanged prepare(); never given to forward()
        item = reader.prepare(e, self.clocks)
        if item is None:
            return Answer("unknown", origin=origin)
        batch = reader.collate([item])
        batch.pop("y")
        with torch.inference_mode():
            p = sum(torch.exp(model(batch)) for model in self.models) / len(self.models)
        pred = int(p.argmax(-1).item())
        if not 0 <= pred < len(e["cands"]):
            raise ValueError("out-of-range candidate")
        return Answer("ok", pred, self.ids, origin)


def sdk_decision(root, rgb, query_rgb, goal, clocks, query_clock, models, *, evidence_format="jsonl", budget_ms=5000):
    from robot_memory import Config, Memory, Query, Registry, SensorSample
    ids = tuple(f"episode:{i}" for i in range(1, len(rgb) + 2))
    factory = lambda: NBTRetriever(ids, clocks, query_clock, models)
    registry = Registry().register("retriever", "s20_nbt", factory)
    # The retained views are materialized before SDK ingress. No hidden full-history store.
    config = Config(root, writer="off", retriever="s20_nbt", topics=TOPICS,
                    segment_size=64, evidence_format=evidence_format)
    with Memory(config, registry) as m:
        for i, (img, topic) in enumerate(zip([*rgb, query_rgb], [TOPICS[0]] * len(rgb) + [TOPICS[1]], strict=True), 1):
            b = img.tobytes()
            payload = {"rgb": base64.b64encode(b).decode("ascii"),
                       "sha256": hashlib.sha256(b).hexdigest()}
            if topic == TOPICS[1]:
                payload["goal"] = goal
            m.capture(SensorSample("episode", i, i, topic, payload))
        m.flush()
        answer = m.client().recall(Query("episode", "cup", PRED, len(ids), len(ids), deadline_ms=budget_ms))
        if answer.status not in ("ok", "unknown"):
            raise RuntimeError(f"SDK run failed: {answer.status}: {answer.detail}")
        if answer.status == "ok" and answer.evidence != ids:
            raise RuntimeError("grounding IDs differ")
        return (-1 if answer.status == "unknown" else answer.value), answer.evidence


def weights(path):
    import torch
    from reader import NBT
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    pins = {}
    for line in (ROOT / "data/CHECKPOINTS.sha256").read_text().splitlines():
        h, n = line.split()
        pins[n] = h
    out = []
    for f in range(1, 5):
        for s in (1, 2):
            n = f"nbt_f{f}_s{s}.pt"
            data = (path / n).read_bytes()
            if hashlib.sha256(data).hexdigest() != pins[n]:
                raise ValueError(f"incorrect checkpoint: {n}")
            model = NBT()
            model.load_state_dict(torch.load(io.BytesIO(data), map_location="cpu", weights_only=True))
            out.append(model.eval())
    return out


def totals(rows):
    c = {}
    for x in rows:
        k = (x["condition"], x["clock"], x["method"], x["K"], x["task"])
        a = c.setdefault(k, Counter())
        a.update(n=1, correct=int(x["choice"] == x["truth"]), abstain=int(x["choice"] < 0))
    return [dict(zip(("condition", "clock", "method", "K", "task"), k), **dict(v)) for k, v in sorted(c.items())]


def frozen(args):
    import numpy as np
    import archive20 as a
    import detectors as d
    import authors
    import four_selectors as sel
    roster, eligible, main, timing, aks, edits = a.load_inputs(args.inputs / "inputs")
    if args.plan:
        supplied = a.jr(args.plan)
        if supplied != seed_plan(supplied["evaluation_seed"], supplied["per_task"], roster.values()):
            raise ValueError("invalid or stale plan")
        member = set(supplied["scene_seeds"])
    else:
        member = None
    keys = [k for k, r in sorted(eligible.items()) if r["k16_common"] and (member is None or k[1] in member)]
    if not keys:
        raise ValueError("no eligible cases")
    source_mode = bool(args.framesamp_dir or args.tsn_dataset or args.aks_source)
    if source_mode:
        if not all((args.framesamp_dir, args.tsn_dataset, args.aks_source)):
            raise ValueError("pass all three author source paths")
        select, sp = authors.configure(args.framesamp_dir, args.tsn_dataset, args.aks_source, False, False)
    else:
        select, sp = lambda rgb, scores, k: sel.select(rgb, scores, k, sel.configured_aks), {"mode": "local ports checked against frozen indices"}
    models = weights(args.inputs / "weights")
    conditions = ("orig", "e00", "e20") if args.timing == "aligned" else a.CONDS if args.timing == "all" else ("orig",)
    rows = []
    args.out.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(prefix="s20-sdk-") as scratch, (args.out / "decisions.jsonl").open("x") as j:
        root = Path(scratch)
        for i, key in enumerate(keys, 1):
            gate = eligible[key]
            # Verify raw bytes and the query candidate acceptance gate. Detections on the
            # history are performed only inside the plugin, on retained pixels.
            raw = (args.inputs / "test/test_s20" / key[0] / f"seed_{key[1]}.npz").read_bytes()
            if a.sha(raw) != gate["source_sha256"]:
                raise ValueError(f"wrong source file: {key}")
            with np.load(io.BytesIO(raw), allow_pickle=False) as z:
                meta, thumb = json.loads(str(z["meta"])), z["thumb"]
            H = gate["H"]
            if thumb.shape != (H+1, 64, 64, 3) or thumb.dtype != np.uint8 or meta["query_index"] != H:
                raise ValueError("invalid clip shape")
            query = thumb[H]
            cand = d.whites(query)
            dist = np.linalg.norm(cand - np.asarray(meta["target_px"]) / 4, axis=1)
            truth = int(dist.argmin())
            if (len(cand), truth) != (gate["candidates"], gate["label"]) or float(dist.min()) > 3:
                raise ValueError("query label gate differs")
            goal = d.COLOURS.index(meta["goal"])
            sal = np.asarray(aks[key]["scores"], dtype=np.float64)
            if aks[key]["source_sha256"] != gate["source_sha256"] or len(sal) != H:
                raise ValueError("cached relevance provenance differs")
            # Source frames may repeat under an edited clock; duplicates retain separate
            # evidence IDs, as in the original timestamp-restoration analysis.
            cache = {}
            for cond in conditions:
                if cond == "orig":
                    map_ix = np.arange(H); h = H
                elif key[0] != TASKS[0] or key[1] not in edits:
                    continue
                else:
                    g = edits[key[1]]
                    repeats = np.ones(H+1, dtype=int)
                    edit = int(cond[1:])
                    repeats[[62, 113, H-1]] += [edit, 20-edit, 10]
                    mapped = np.repeat(np.arange(H+1), repeats)
                    if a.sha(thumb[mapped].tobytes()) != g["conditions"][cond]["edited_sha256"]:
                        raise ValueError("edited view hash differs")
                    map_ix = mapped[:-1]; h = len(map_ix)
                stream = thumb[map_ix]
                for k in (8, 16):
                    for method, ix in select(stream, sal[map_ix], k).items():
                        expected = main[key, k, method] if cond == "orig" else timing[key[1], cond, k, method]
                        if ix != expected:
                            raise ValueError(f"indices differ: {key}, {cond}, {k}, {method}")
                        physical = tuple(int(map_ix[x]) for x in ix)
                        clocks = [("source", physical, H)] if cond == "orig" else [
                            ("edited", ix, h), ("source", physical, H)]
                        for name, times, qtime in clocks:
                            token = (physical, times, qtime)
                            if token not in cache:
                                with TemporaryDirectory(dir=root) as store:
                                    cache[token] = sdk_decision(Path(store), thumb[list(physical)], query,
                                        goal, times, qtime, models, evidence_format=args.format)
                            choice, evidence = cache[token]
                            row = dict(task=key[0], seed=key[1], K=k, method=method,
                                       condition=cond, clock=name, choice=choice, truth=truth,
                                       indices=ix, source_indices=physical, cited_samples=len(evidence))
                            rows.append(row)
                            j.write(json.dumps(row, sort_keys=True) + "\n")
            if i % 50 == 0 or i == len(keys):
                print(f"{i}/{len(keys)} task episodes, {len(rows)} scored arms", flush=True)
    dump(args.out / "summary.json", {"sdk_commit_required": SDK, "episodes": len(keys),
          "selection": sp, "conditions": conditions, "format": args.format, "totals": totals(rows),
          "python": platform.python_version(), "platform": platform.system(),
          "inputs_sha256": a.filehash(args.inputs / "inputs/CHECKSUMS.json"),
          "plan": supplied if args.plan else None})


def fresh(args):
    """Run the two core selectors on freshly rendered clips. No frozen labels or CLIP cache."""
    import numpy as np
    import anchored_motion
    import detectors as d
    import four_selectors as sel
    models = weights(args.inputs / "weights")
    paths = sorted(p for task in TASKS for p in (args.clips / task).glob("seed_*.npz"))
    if not paths:
        raise ValueError("no freshly rendered clips")
    rows, excluded = [], []
    args.out.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(prefix="s20-fresh-") as tmp, (args.out / "decisions.jsonl").open("x") as f:
        for episode in paths:
            with np.load(episode, allow_pickle=False) as z:
                m, rgb = json.loads(str(z["meta"])), z["thumb"]
            H = m["query_index"]; seed = int(m["seed"])
            if (m["task"] != episode.parent.name or episode.name != f"seed_{seed}.npz"
                    or seed < 2_000_000 or m["generator"] != "S12-gt"
                    or rgb.shape != (H+1,64,64,3) or rgb.dtype != np.uint8):
                raise ValueError(f"not a matching fresh clip: {episode.name}")
            candidates = d.whites(rgb[H])
            dist = np.linalg.norm(candidates - np.asarray(m["target_px"]) / 4, axis=1)
            if H < 16 or len(candidates) < 2 or float(dist.min()) > 3:
                excluded.append({"task": m["task"], "seed": seed, "reason": "query eligibility gate"})
                continue
            for K in (8, 16):
                for method, ix in (("FrameSamp", sel.framesamp(H, K)),
                                   ("Custom_anchored_motion", anchored_motion.select(rgb[:H], K))):
                    with TemporaryDirectory(dir=tmp) as store:
                        choice, evidence = sdk_decision(Path(store), rgb[list(ix)], rgb[H],
                            d.COLOURS.index(m["goal"]), ix, H, models)
                    row = dict(task=m["task"], seed=seed, K=K, method=method, condition="fresh",
                               clock="source", choice=choice, truth=int(dist.argmin()), indices=ix,
                               cited_samples=len(evidence))
                    rows.append(row); f.write(json.dumps(row, sort_keys=True) + "\n")
    dump(args.out / "summary.json", {"scope": "fresh exploratory seeds, not frozen results",
          "episodes_recorded": len(paths), "excluded": excluded, "totals": totals(rows)})
    print(f"Scored {len(rows)} arms; excluded {len(excluded)} clips.")



def main():
    if not __debug__:
        raise SystemExit("Run without -O: the archived input gates use assertions.")
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    g = sub.add_parser("plan", help="sample existing paired S20 scenes using your own random seed")
    g.add_argument("--seed", type=int, required=True)
    g.add_argument("--per-task", type=int, required=True)
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--inputs", type=Path, required=True)
    r = sub.add_parser("replay", help="recompute decisions from actual pixels via mem-ros")
    r.add_argument("--inputs", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--plan", type=Path)
    r.add_argument("--timing", choices=("off", "aligned", "all"), default="off")
    r.add_argument("--format", choices=("jsonl", "mcap"), default="jsonl")
    for arg in ("framesamp-dir", "tsn-dataset", "aks-source"):
        r.add_argument("--" + arg, type=Path)
    q = sub.add_parser("score-new", help="run the two core selectors on new simulator clips")
    q.add_argument("--inputs", type=Path, required=True)
    q.add_argument("--clips", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.mode == "plan":
        with gzip.open(args.inputs / "inputs/roster.jsonl.gz", "rt") as f:
            plan = seed_plan(args.seed, args.per_task, list(map(json.loads, f)))
        dump(args.out, plan)
        print(f"Saved {args.per_task} paired scenes per task to {args.out}")
    elif args.mode == "score-new":
        fresh(args)
    else:
        frozen(args)


if __name__ == "__main__":
    main()
