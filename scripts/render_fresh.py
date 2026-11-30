"""Render explicitly chosen new scene seeds with the separately supplied RoboMME generator kit."""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import time

TASKS = ("VideoUnmaskSwap", "ButtonUnmaskSwap")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=TASKS, required=True)
    p.add_argument("--seed", type=int, nargs="+", required=True)
    p.add_argument("--kit", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sim-python", type=Path, required=True)
    p.add_argument("--robomme-checkout", type=Path, required=True)
    p.add_argument("--vulkan-icd", type=Path, required=True)
    p.add_argument("--dyld-lib", type=Path, required=True)
    a = p.parse_args()
    if not 1 <= len(a.seed) <= 32 or len(a.seed) != len(set(a.seed)) or any(not 2_000_000 <= n <= 2**31-1 for n in a.seed):
        p.error("give 1–32 unique integer seeds in 2000000..2147483647; archived S20 seeds are reserved")
    spec = importlib.util.spec_from_file_location("s20_generation", a.kit.resolve() / "generate_s20.py")
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    g.verify_sources()
    a.research_root = Path.cwd()
    sim, rob, env = g.resolve_runtime(a)
    g.preflight(sim, rob, env)
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    report = {"kind": "new simulator data, not S20 evaluation", "task": a.task,
              "attempted": a.seed, "upstream": g.UPSTREAM, "entries": []}
    for s in a.seed:
        work = out / "logs" / str(s)
        work.mkdir(parents=True, exist_ok=False)
        start = time.monotonic()
        with (work / "render.log").open("x") as log:
            cmd = [str(sim), "-B", str(g.GEN), a.task, str(s), "1", "1", str(out / a.task)]
            try:
                rc = subprocess.run(cmd, cwd=work, env=dict(env, TMPDIR=str(work), MPLCONFIGDIR=str(work)),
                                    stdout=log, stderr=subprocess.STDOUT, timeout=180).returncode
            except subprocess.TimeoutExpired:
                rc = 124
        ep = out / a.task / f"seed_{s}.npz"
        report["entries"].append({"seed": s, "returncode": rc, "status": "generated" if rc == 0 and ep.is_file() else "failed",
                                  "sha256": g.digest(ep) if ep.is_file() else None,
                                  "elapsed_s": round(time.monotonic() - start, 3)})
        (out / "render-receipt.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if any(r["status"] != "generated" for r in report["entries"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
