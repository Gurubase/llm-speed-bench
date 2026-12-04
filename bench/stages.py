#!/usr/bin/env python3
"""Per-stage speed from a Ddosify request log, the numbers the Pareto chart and the capacity table use.

    python3 modal/stages.py runs/speedbench/<run>/1k1k.ndjson [...]          # a table
    python3 modal/stages.py --json runs/speedbench/<run>/1k1k.ndjson         # rows for bench-chart

Per answer: tok/s for the user = output / (end - first token), TPOT = (end - first token) / (output - 1).
Per stage: tok/s per GPU = output tokens / (first send to last end), p50/p99 over answers. Warm-up left out.
The same definitions as Ddosify's HTML report (docs/llm.md), so the two can be checked against each other.
"""
import json
import statistics
import sys
from datetime import datetime


def ts(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * q
    f = int(k)
    return xs[f] if f + 1 >= len(xs) else xs[f] + (xs[f + 1] - xs[f]) * (k - f)


def stages(path):
    by = {}
    for line in open(path):
        if '"type":"request"' not in line:
            continue
        r = json.loads(line)
        if r.get("warmup"):
            continue
        st = by.setdefault(r["stage"], {"reqs": [], "failed": 0})
        if r.get("outcome") != "ok" or not r.get("output_tokens") or r.get("first_token_ms") is None:
            st["failed"] += 1
            continue
        sent, end = ts(r["sent"]), ts(r["time"])
        ft, tot, out = r["first_token_ms"], r["total_ms"], r["output_tokens"]
        st["reqs"].append({"sent": sent, "end": end, "ft": ft, "tot": tot, "out": out, "in": r.get("input_tokens")})
    rows = []
    for name, st in by.items():
        q = st["reqs"]
        if not q:
            continue
        dec = [(x["tot"] - x["ft"]) / 1000 for x in q]
        user = [x["out"] / d for x, d in zip(q, dec) if d > 0]
        tpot = [(x["tot"] - x["ft"]) / (x["out"] - 1) for x in q if x["out"] > 1]
        wall = max(x["end"] for x in q) - min(x["sent"] for x in q)
        rows.append({"stage": name, "n": len(q), "failed": st["failed"],
                     "c": int(name.split("=")[1]) if name.startswith("c=") else name,
                     "x": statistics.median(user), "y": sum(x["out"] for x in q) / wall,
                     "ttft50": pct([x["ft"] for x in q], .5), "ttft99": pct([x["ft"] for x in q], .99),
                     "tpot50": pct(tpot, .5), "tpot99": pct(tpot, .99),
                     "e2e50": pct([x["tot"] for x in q], .5), "e2e99": pct([x["tot"] for x in q], .99),
                     # prefill speed as the reader feels it: input tokens over time to first token, median answer
                     "prefill": statistics.median([x["in"] / (x["ft"] / 1000) for x in q if x["in"] and x["ft"] > 0] or [0]),
                     "in50": pct([x["in"] for x in q if x["in"]], .5)})
    def order(r):
        # closed-loop stages by concurrency, then open-loop ones by arrival rate ("2.5/s")
        return (0, r["c"]) if not isinstance(r["c"], str) else (1, float(r["c"].split("/")[0]))
    return sorted(rows, key=order)


if __name__ == "__main__":
    as_json = "--json" in sys.argv
    for p in [a for a in sys.argv[1:] if a != "--json"]:
        rows = stages(p)
        if as_json:
            print(json.dumps({"file": p, "points": rows}))
            continue
        print(f"== {p}")
        print(f"{'stage':>6} {'n':>4} {'fail':>4} {'tok/s/user':>10} {'tok/s/GPU':>9} {'TTFT p50':>8} {'p99':>6} {'TPOT p50':>8} {'p99':>6} {'E2E p50':>8} {'p99':>7} {'prefill':>8} {'in p50':>6}")
        for r in rows:
            print(f"{r['stage']:>6} {r['n']:>4} {r['failed']:>4} {r['x']:>10.1f} {r['y']:>9.0f} {r['ttft50']:>8.0f} {r['ttft99']:>6.0f} {r['tpot50']:>8.2f} {r['tpot99']:>6.2f} {r['e2e50']:>8.0f} {r['e2e99']:>7.0f} {r['prefill']:>8.0f} {r['in50']:>6.0f}")
