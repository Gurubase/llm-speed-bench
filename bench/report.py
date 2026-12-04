#!/usr/bin/env python3
"""Every run of a bench day as one CSV and bench-chart specs for the post.

    python3 modal/report.py runs/speedbench/20261204-* --csv out.csv --charts out-charts.json

A run directory is named <GPU>-<engine>-<model>-mtp<k>-mbt<n>-<label>; each <scenario>.ndjson in it is one curve.
Smoke runs are left out. When a configuration was run twice, the later run wins.
"""
import argparse
import csv
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from stages import stages  # noqa: E402

NAME = re.compile(r"^(?P<gpu>[^-]+)-(?P<engine>vllm|sglang)-(?P<model>.+)-mtp(?P<mtp>\d+)-mbt(?P<mbt>\d+)-(?P<label>[^-]+)$")


def _counters(path):
    t = path.read_text()
    acc = re.search(r"^vllm:spec_decode_num_accepted_tokens_total\{[^}]*\} ([\d.e+]+)", t, re.M)
    drafts = re.search(r"^vllm:spec_decode_num_drafts_total\{[^}]*\} ([\d.e+]+)", t, re.M)
    return (float(acc.group(1)), float(drafts.group(1))) if acc and drafts else None


def acceptance(run, scenario):
    """Mean acceptance length of one workload. vLLM's counters accumulate over a run, so this workload's share is
    its snapshot minus the previous workload's (the counters only grow, which orders the snapshots). It includes
    the workload's warm-up. SGLang reports a gauge of recent steps, read as is."""
    m = run / f"{scenario}.metrics"
    if not m.exists():
        return None
    mine = _counters(m)
    if mine:
        earlier = [c for c in (_counters(o) for o in run.glob("*.metrics") if o != m) if c and c[1] < mine[1]]
        prev = max(earlier, key=lambda c: c[1]) if earlier else (0.0, 0.0)
        drafts = mine[1] - prev[1]
        return 1 + (mine[0] - prev[0]) / drafts if drafts else None
    sg = re.search(r"^sglang:spec_accept_length\{[^}]*\} ([\d.e+]+)", m.read_text(), re.M)
    return float(sg.group(1)) if sg and float(sg.group(1)) else None


def collect(dirs, smoke=False, reps=False):
    """reps=False: one row per configuration point, repeat runs (label rep*) left out. reps=True: the repeats too,
    keyed by label, for the noise estimate."""
    rows = {}
    for d in sorted(dirs):
        for run in sorted(pathlib.Path(d).glob("*")):
            m = NAME.match(run.name)
            if not m or (m["label"] == "smoke" and not smoke) or (m["label"].startswith("rep") and not reps):
                continue
            for nd in run.glob("*.ndjson"):
                sc = nd.stem
                al = acceptance(run, sc)
                for r in stages(nd):
                    # A run with flags beyond the recipe (label tuned*) is its own configuration, never a replacement.
                    variant = m["label"] if m["label"].startswith("tuned") else ""
                    key = (m["engine"], m["model"], int(m["mtp"]), variant, sc, str(r["c"])) + ((m["label"],) if reps else ())
                    rows[key] = {"gpu": m["gpu"], "engine": m["engine"], "model": m["model"], "mtp": int(m["mtp"]), "variant": variant,
                                 "label": m["label"], "scenario": sc, "run": run.name, "al": al, **r}
    return list(rows.values())


def short(model):
    return model.removesuffix("-FP8")


LABEL = {"vllm": "vLLM", "sglang": "SGLang"}


def series_name(r):
    return f'{short(r["model"])} {LABEL[r["engine"]]} {"MTP " + str(r["mtp"]) if r["mtp"] else "no MTP"}'


def charts(rows, scenarios=None, configs=None, kind="pareto", title=None, metrics=None):
    """One bench-chart spec. scenarios: the groups, in order. configs: (engine, model substring, mtp) to keep."""
    # A point where more than 1% of requests failed (timeouts behind a queue) would average the survivors only.
    closed = [r for r in rows if isinstance(r["c"], int) and r["failed"] <= 0.01 * (r["n"] + r["failed"])]
    if scenarios:
        closed = [r for r in closed if r["scenario"] in scenarios]
    if configs:
        closed = [r for r in closed if not r["variant"] and any(r["engine"] == e and m in r["model"] and r["mtp"] == k for e, m, k in configs)]
    groups = scenarios or sorted({r["scenario"] for r in closed})
    series = {}
    for r in sorted(closed, key=lambda r: r["c"]):
        name = series_name(r)
        q4 = "Qwen4" in r["model"]
        tone = ("red-deep" if r["engine"] == "vllm" else "red") if q4 else ("ink" if r["engine"] == "vllm" else "muted")
        s = series.setdefault((r["scenario"], name), {"group": r["scenario"], "name": name, "emphasis": q4, "tone": tone,
                                                      "marker": "circle" if r["engine"] == "vllm" else ("square" if q4 else "diamond"),
                                                      "dashed": r["mtp"] == 0, "points": []})
        p = {"c": r["c"], "x": round(r["x"], 1), "y": round(r["y"]), "ttft50": round(r["ttft50"]), "ttft99": round(r["ttft99"]),
             "tpot50": round(r["tpot50"], 2), "tpot99": round(r["tpot99"], 1), "e2e50": round(r["e2e50"]),
             "e2e99": round(r["e2e99"]), "prefill": round(r["prefill"])}
        if r["al"]:
            p["al"] = round(r["al"], 2)
        s["points"].append(p)
    spec = {"kind": kind, "groupLabel": "Workload", "groups": [{"id": g, "label": GROUP_LABEL.get(g, g)} for g in groups],
            "series": list(series.values())}
    if title:
        spec["title"] = title
    if kind == "pareto":
        spec |= {"x": {"label": "tokens/s per user"}, "y": {"label": "tokens/s per GPU"},
                 "slo": [{"label": "Interactive, TPOT 30 ms", "x": round(1000 / 30, 1)}, {"label": "Conversational, TPOT 100 ms", "x": 10}]}
    if metrics:
        spec["metrics"] = metrics
    return spec


def picked_chart(rows, scenarios, picks, kind="pareto", title=None, metrics=None, note=None, source=None):
    """A chart of chosen series, each styled by hand: picks are dicts with engine, model (substring), mtp, variant
    ("" for the recipe run) and the series fields BenchChart reads (name, label, tone, marker, dashed)."""
    closed = [r for r in rows if isinstance(r["c"], int) and r["scenario"] in scenarios
              and r["failed"] <= 0.01 * (r["n"] + r["failed"])]
    series = []
    for sc in scenarios:
        for pk in picks:
            pts = sorted((r for r in closed if r["scenario"] == sc and r["engine"] == pk["engine"] and pk["model"] in r["model"]
                          and r["mtp"] == pk["mtp"] and r["variant"] == pk.get("variant", "")), key=lambda r: r["c"])
            if not pts:
                continue
            style = {k: pk[k] for k in ("name", "label", "tone", "marker", "dashed") if k in pk}
            series.append({"group": sc, "emphasis": pk.get("tone", "").startswith("red"), **style, "points": [
                {"c": r["c"], "x": round(r["x"], 1), "y": round(r["y"]), "ttft50": round(r["ttft50"]), "ttft99": round(r["ttft99"]),
                 "tpot50": round(r["tpot50"], 2), "tpot99": round(r["tpot99"], 1), "e2e50": round(r["e2e50"]),
                 "e2e99": round(r["e2e99"]), "prefill": round(r["prefill"]), **({"al": round(r["al"], 2)} if r["al"] else {})}
                for r in pts]})
    groups = [g for g in scenarios if any(s_["group"] == g for s_ in series)]
    spec = {"kind": kind, "groupLabel": "Workload", "groups": [{"id": g, "label": GROUP_LABEL.get(g, g)} for g in groups],
            "series": series}
    if kind == "pareto":
        spec |= {"x": {"label": "tokens/s per user"}, "y": {"label": "tokens/s per GPU"}}
    for k, v in (("title", title), ("metrics", metrics), ("note", note), ("source", source)):
        if v:
            spec[k] = v
    return spec


GROUP_LABEL = {"1k1k": "1k/1k prose", "1k1k-code": "1k/1k code", "1k1k-tr": "1k/1k Turkish", "8k1k": "8k/1k",
               "1k8k": "1k/8k", "32k1k": "32k/1k"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--csv")
    ap.add_argument("--charts")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    rows = collect(a.dirs, a.smoke)
    cols = ["gpu", "engine", "model", "mtp", "variant", "scenario", "stage", "n", "failed", "x", "y", "ttft50", "ttft99", "tpot50", "tpot99",
            "e2e50", "e2e99", "prefill", "in50", "al", "run"]
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in sorted(rows, key=lambda r: (r["scenario"], r["model"], r["engine"], r["mtp"], str(r["c"]))):
                w.writerow({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
    if a.charts:
        pathlib.Path(a.charts).write_text(json.dumps(charts(rows), indent=1))
    print(f"{len(rows)} rows")
