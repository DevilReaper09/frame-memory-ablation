"""Compare hash-pinned author index rules to every stored matched S20 index gate."""
import argparse
import io
import json
from pathlib import Path
import numpy as np
import archive20 as a
import authors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--framesamp-dir", type=Path, required=True)
    p.add_argument("--tsn-dataset", type=Path, required=True)
    p.add_argument("--aks-source", type=Path, required=True)
    q = p.parse_args()
    _, roster, main, timing, aks, edits = a.load_inputs(q.inputs / "inputs")
    pick, pins = authors.configure(q.framesamp_dir, q.tsn_dataset, q.aks_source, False, False)
    counts = {"main": 0, "timing": 0}
    for key, r in sorted(roster.items()):
        if not r["k16_common"]:
            continue
        source = (q.inputs / "test/test_s20" / key[0] / f"seed_{key[1]}.npz").read_bytes()
        if a.sha(source) != r["source_sha256"]:
            raise ValueError(f"wrong source file: {key}")
        with np.load(io.BytesIO(source), allow_pickle=False) as z:
            rgb = z["thumb"]
        h = r["H"]
        rel = np.asarray(aks[key]["scores"])
        for k in a.KS:
            for method, ix in pick(rgb[:h], rel, k).items():
                if ix != main[key, k, method]:
                    raise ValueError(f"main mismatch: {key} / {k} / {method}")
                counts["main"] += 1
        if key[0] != a.TASKS[0] or key[1] not in edits:
            continue
        for cond in a.CONDS:
            rep = np.ones(h+1, dtype=int)
            if cond != "orig":
                v = int(cond[1:])
                rep[[62,113,h-1]] += (v,20-v,10)
            m = np.repeat(np.arange(h+1), rep)
            if a.sha(rgb[m].tobytes()) != edits[key[1]]["conditions"][cond]["edited_sha256"]:
                raise ValueError(f"timing view mismatch: {key} / {cond}")
            m = m[:-1]
            for k in a.KS:
                for method, ix in pick(rgb[m], rel[m], k).items():
                    if ix != timing[key[1], cond, k, method]:
                        raise ValueError(f"timing index mismatch: {key} / {cond} / {k} / {method}")
                    counts["timing"] += 1
    print(json.dumps({"counts": counts, "author_source": pins}, indent=2))


if __name__ == "__main__":
    main()
