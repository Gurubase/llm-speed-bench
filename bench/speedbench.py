"""Speed bench on Modal: one vLLM engine and Ddosify in the same container, a closed-loop concurrency sweep per
scenario, every artefact pulled back to runs/.

    modal run modal/speedbench.py::corpus                       # once: the real-text corpus into a Volume
    modal run modal/speedbench.py --gpu H200 --model Qwen/Qwen3.8-27B-FP8 --mtp 3 --mbt 32768 \
        --scenarios 1k1k --levels 1,8,32 --label dry

Ddosify measures from localhost, so no network sits inside TTFT. The engine's startup log (KV cache size, the
concurrency it can hold), nvidia-smi, the image digest and /metrics after each scenario travel with the result.
"""

import json
import os
import pathlib
import subprocess
import time
import urllib.request

import modal

# Day-0 Qwen4 images (04.12.2026); both models run on the same build of each engine.
VLLM = os.environ.get("BENCH_VLLM", "qwen4")
VLLM_DIGEST = os.environ.get("BENCH_VLLM_DIGEST", "sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286")
SGLANG = os.environ.get("BENCH_SGLANG", "qwen4")
SGLANG_DIGEST = os.environ.get("BENCH_SGLANG_DIGEST", "sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd")
DDOSIFY = os.environ.get("BENCH_DDOSIFY", "2.4.0")
PORT = 8000
HOURS = 3600

# Input and output tokens of each scenario, as InferenceMAX names them. A "-code" or "-tr" suffix takes that corpus:
# with speculative decoding on, acceptance follows how predictable the generated text is.
SCENARIOS = {"1k1k": (1024, 1024), "1k8k": (1024, 8192), "8k1k": (8192, 1024), "32k1k": (32768, 1024)}
CORPORA = {"": "/corpus/wikipedia-en.txt", "code": "/corpus/code-permissive.txt", "tr": "/corpus/wikipedia-tr.txt"}
# Each model card's non-thinking recommendation; the speed of real use, not of greedy decoding.
SAMPLING = {"Qwen/Qwen3.8-27B": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5},
            "Qwen/Qwen4-35B-A3B": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}}


def sampling(model):
    base = model.removesuffix("-FP8").removesuffix("-NVFP4")
    if base not in SAMPLING:
        raise ValueError(f"no sampling recommendation recorded for {model}: add the model card's to SAMPLING")
    return SAMPLING[base]


def scenario(name):
    shape, _, content = name.partition("-")
    return SCENARIOS[shape], CORPORA[content]

DDOSIFY_INSTALL = (
    "RUN python3 -c \"import urllib.request as u; u.urlretrieve("
    f"'https://github.com/getanteon/anteon/releases/download/v{DDOSIFY}/ddosify_{DDOSIFY}_linux_amd64.tar.gz', '/tmp/d.tgz')\""
    " && tar -xzf /tmp/d.tgz -C /usr/local/bin ddosify && rm /tmp/d.tgz && ddosify version"
)
# Both engines report usage to their authors unless told not to.
QUIET = {"HF_HOME": "/hf", "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "SGLANG_DISABLE_USAGE_STATS": "1"}
IMAGES = {
    "vllm": f"vllm/vllm-openai:{VLLM}@{VLLM_DIGEST}",
    "sglang": f"lmsysorg/sglang:{SGLANG}@{SGLANG_DIGEST}",
}


def engine_image(engine):
    return (
        modal.Image.from_registry(IMAGES[engine])
        .entrypoint([])
        .dockerfile_commands(['RUN ln -sf "$(command -v python3)" /usr/local/bin/python', DDOSIFY_INSTALL])
        .env(QUIET)
    )


weights = modal.Volume.from_name("speedbench-hf-cache", create_if_missing=True)
corpus_vol = modal.Volume.from_name("speedbench-corpus", create_if_missing=True)
# torch.compile and CUDA graph artefacts: about five of the seven minutes a cold start takes. The cache keys on the
# shape, not on the speculative config, so each model x MTP setting gets its own directory.
compiled = modal.Volume.from_name("speedbench-vllm-cache", create_if_missing=True)
app = modal.App("speedbench")


@app.function(image=modal.Image.debian_slim().pip_install("pyarrow==21.0.0", "huggingface_hub==0.36.0"),
              volumes={"/corpus": corpus_vol}, timeout=2 * HOURS)
def corpus(shards: int = 3, lang: str = "en"):
    """Wikipedia (CC BY-SA 4.0), articles as plain text: enough distinct text that no two requests share a prefix.
    lang "tr" is the Turkish half of the MTP runs: a drafter trained mostly on English accepts less of it."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    from huggingface_hub import list_repo_files

    files = sorted(f for f in list_repo_files("wikimedia/wikipedia", repo_type="dataset") if f.startswith(f"20231101.{lang}/"))
    out = pathlib.Path(f"/corpus/wikipedia-{lang}.txt")
    with out.open("w") as f:
        for name in files[:shards]:
            p = hf_hub_download("wikimedia/wikipedia", name, repo_type="dataset")
            for batch in pq.ParquetFile(p).iter_batches(columns=["text"], batch_size=2000):
                for t in batch.column("text").to_pylist():
                    if len(t) > 2000:
                        f.write(t.replace("\n\n", "\n").strip() + "\n\n")
    corpus_vol.commit()
    return out.stat().st_size


@app.function(image=modal.Image.debian_slim().pip_install("pyarrow==21.0.0", "huggingface_hub==0.36.0"),
              volumes={"/corpus": corpus_vol}, timeout=2 * HOURS)
def code_corpus(shards: int = 4):
    """Source files under permissive licences from codeparrot/github-code-clean, for the code half of the MTP runs."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    keep = {"mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "isc"}
    langs = {"Python", "JavaScript", "TypeScript", "Go", "Java", "C++", "Rust"}
    out = pathlib.Path("/corpus/code-permissive.txt")
    with out.open("w") as f:
        for i in range(shards):
            p = hf_hub_download("codeparrot/github-code-clean", f"data/train-{i:05d}-of-00880.parquet", repo_type="dataset")
            for b in pq.ParquetFile(p).iter_batches(columns=["code", "license", "language"], batch_size=2000):
                for code, lic, lang in zip(b.column("code").to_pylist(), b.column("license").to_pylist(), b.column("language").to_pylist()):
                    if lic in keep and lang in langs and 2000 < len(code) < 60000:
                        f.write(code.strip() + "\n\n")
    corpus_vol.commit()
    return out.stat().st_size


def is_qwen4(model):
    return "Qwen4" in model


def serve_args(engine, model, spec, mbt, max_len, mem, extra=""):
    """Each model's published H200 recipe for that engine (vLLM recipes.vllm.ai, SGLang cookbook, read 04.12.2026),
    plus what the bench needs: one name, a context cap, the port. spec is the MTP draft length, 0 for none."""
    q4 = is_qwen4(model)
    if engine == "vllm":
        args = ["vllm", "serve", model, "--served-model-name", "bench", "--max-model-len", str(max_len),
                "--gpu-memory-utilization", str(mem), "--max-num-batched-tokens", str(mbt), "--max-num-seqs", "256",
                "--enable-prefix-caching", "--language-model-only", "--host", "127.0.0.1", "--port", str(PORT)]
        if q4:
            args += ["--trust-remote-code", "--kv-cache-dtype", "nvfp4", "--attention-config.indexer_kv_dtype", "fp8",
                     "--reasoning-parser", "qwen4"]
        else:
            args += ["--reasoning-parser", "qwen3"]
        if spec:
            cfg = {"method": "mtp", "num_speculative_tokens": spec}
            if q4:
                cfg["index_share_for_mtp_iteration"] = True
            args += ["--speculative-config", json.dumps(cfg)]
        return args + extra.split()
    args = ["python3", "-m", "sglang.launch_server", "--model-path", model, "--served-model-name", "bench",
            "--context-length", str(max_len), "--trust-remote-code", "--tp", "1", "--enable-metrics",
            "--host", "127.0.0.1", "--port", str(PORT)]
    if q4:
        args += ["--qsa-indexer-dtype", "fp8_e4m3", "--linear-attn-prefill-backend", "flashinfer",
                 "--linear-attn-decode-backend", "flashinfer", "--mamba-ssm-dtype", "bfloat16", "--reasoning-parser", "qwen4"]
    else:
        args += ["--kv-cache-dtype", "fp8_e4m3", "--mem-fraction-static", "0.85", "--attention-backend", "flashinfer",
                 "--chunked-prefill-size", str(mbt), "--max-prefill-tokens", str(mbt), "--reasoning-parser", "qwen3"]
    if spec:
        args += ["--speculative-algorithm", "NEXTN" if q4 else "EAGLE", "--speculative-num-steps", str(spec),
                 "--speculative-eagle-topk", "1", "--speculative-num-draft-tokens", str(spec + 1)]
        if q4:
            args += ["--linear-attn-verify-backend", "triton"]
    # Flags beyond the recipe, e.g. a higher running-request cap; the run's label says so.
    return args + extra.split()


def engine_env(engine, model, cache):
    env = dict(os.environ)
    if engine == "vllm":
        env.update(VLLM_CACHE_ROOT=cache, VLLM_USE_RUST_FRONTEND="1")
    else:
        env.update(XDG_CACHE_HOME=cache, TRITON_CACHE_DIR=f"{cache}/triton", SGLANG_DG_CACHE_DIR=f"{cache}/deep_gemm")
    return env


def wait_healthy(proc, log, timeout=40 * 60):
    end = time.time() + timeout
    while time.time() < end:
        if proc.poll() is not None:
            raise RuntimeError(f"engine exited {proc.returncode}:\n" + log.read_text()[-4000:])
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
            return
        except Exception:
            time.sleep(5)
    raise TimeoutError("engine not healthy:\n" + log.read_text()[-4000:])


def levels_stages(levels, rounds, floor):
    # Closed loop: at most c in flight, `count` iterations, the next level starts when this one has finished.
    return [{"name": f"c={c}", "concurrency": c, "count": max(rounds * c, floor)} for c in levels]


def rate_stages(rates, seconds):
    # Open loop, MLPerf Server style: arrivals as a Poisson process at each rate, whatever the earlier answers do.
    return [{"name": f"{r:g}/s", "duration": seconds, "count": max(1, round(r * seconds))} for r in rates]


def ddosify_config(name, model, levels, rounds, floor, model_dir, seed, rates=None, seconds=180):
    (isl, osl), corpus = scenario(name)
    smp = dict(sampling(model))
    if rates:
        warm = {"name": "warm-up", "warmup": True, "duration": 60, "count": max(4, round(min(rates) * 60))}
        load = {"manual_load": [warm] + rate_stages(rates, seconds), "load_spread": "poisson"}
    else:
        warm = {"name": "warm-up", "warmup": True, "concurrency": min(4, max(levels)), "count": 8}
        load = {"manual_load": [warm] + levels_stages(levels, rounds, floor)}
    return {
        "llm": {"url": f"http://127.0.0.1:{PORT}/v1/chat/completions", "model": "bench", "max_tokens": osl,
                "ignore_eos": True, "input_tokens": isl, "dataset": {"path": corpus, "format": "txt"},
                "tokenizer": tokenizer_path(model_dir), "temperature": smp.pop("temperature"),
                "extra_body": {**smp, "chat_template_kwargs": {"enable_thinking": False}}},
        **load,
        "capacity": {"gpus": 1}, "seed": seed, "request_log": True,
    }


def crosscheck_run(out, sc, levels, rounds, floor, mdir, seed):
    # vllm bench serve on random tokens: the reference the Ddosify numbers are checked against (MTP off).
    (isl, osl), _ = scenario(sc)
    for c in levels:
        with (out / f"vllmbench-{sc}-c{c}.log").open("w") as lf:
            subprocess.run(["vllm", "bench", "serve", "--backend", "openai-chat", "--base-url", f"http://127.0.0.1:{PORT}",
                            "--endpoint", "/v1/chat/completions", "--model", "bench", "--tokenizer", mdir,
                            "--dataset-name", "random", "--random-input-len", str(isl), "--random-output-len", str(osl),
                            "--ignore-eos", "--max-concurrency", str(c), "--num-prompts", str(max(rounds * c, floor)), "--num-warmups", str(min(c, 8)),
                            "--percentile-metrics", "ttft,tpot,itl,e2el", "--metric-percentiles", "50,99",
                            "--save-result", "--save-detailed", "--result-dir", str(out), "--result-filename", f"vllmbench-{sc}-c{c}.json",
                            "--seed", str(seed)], stdout=lf, stderr=subprocess.STDOUT)


def tokenizer_path(mdir):
    # Qwen4 ships its reference tokenizer as tiktoken; tokenizer-compat/ holds the same BPE vocabulary as tokenizer.json.
    for rel in ("tokenizer.json", "tokenizer-compat/tokenizer.json"):
        if os.path.exists(f"{mdir}/{rel}"):
            return f"{mdir}/{rel}"
    raise FileNotFoundError(f"no tokenizer.json under {mdir}")


def model_dir(model):
    from huggingface_hub import snapshot_download

    return snapshot_download(model, cache_dir="/hf/hub")


STARTUP_KEYS = ("KV cache", "Maximum concurrency", "Mamba", "max_total_num_tokens", "max_running_requests",
                "mem usage", "accept", "Loading weights took", "available_gpu_mem")
# /hf, not ~/.cache/huggingface: the SGLang image ships files there and Modal mounts only on an empty path.
VOLUMES = {"/hf": weights, "/corpus": corpus_vol, "/vllm-cache": compiled}
# The n-gram table of Qwen4 (about 20 GB at FP8) lives in host memory.
FN = dict(gpu="H200", volumes=VOLUMES, timeout=12 * HOURS, memory=96 * 1024)


@app.function(image=engine_image("vllm"), **FN)
def bench_vllm(*a, **k):
    return run_bench("vllm", *a, **k)


@app.function(image=engine_image("sglang"), **FN)
def bench_sglang(*a, **k):
    return run_bench("sglang", *a, **k)


def run_bench(engine, model: str, mtp: int, mbt: int, scenarios: list, levels: list, rounds: int, floor: int,
              max_len: int, mem: float, seed: int, crosscheck: bool, ddosify: bool, rates: list = None, seconds: int = 180,
              extra: str = ""):
    out = pathlib.Path("/tmp/out")
    out.mkdir()
    files = {}
    mdir = model_dir(model)
    weights.commit()
    vlog = out / f"{engine}.log"
    gpu_name = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    cache = f"/vllm-cache/{engine}/{gpu_name.replace(' ', '_')}/{model.replace('/', '_')}-mtp{mtp}-mbt{mbt}"
    env = engine_env(engine, model, cache)
    with vlog.open("w") as lf:
        proc = subprocess.Popen(serve_args(engine, mdir, mtp, mbt, max_len, mem, extra), stdout=lf, stderr=subprocess.STDOUT, env=env)
    try:
        wait_healthy(proc, vlog)
        version = (["vllm", "--version"] if engine == "vllm" else ["python3", "-c", "import sglang; print(sglang.__version__)"])
        fp = {"engine": engine, "image": IMAGES[engine], "ddosify": DDOSIFY, "model": model, "mtp": mtp,
              "max_num_batched_tokens": mbt, "max_model_len": max_len, "gpu_memory_utilization": mem,
              "serve": serve_args(engine, model, mtp, mbt, max_len, mem, extra),
              "nvidia_smi": subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,power.limit,clocks.max.sm,compute_cap",
                                            "--format=csv,noheader"], capture_output=True, text=True).stdout.strip(),
              "engine_version": subprocess.run(version, capture_output=True, text=True).stdout.strip(),
              "engine_startup": [l for l in vlog.read_text().splitlines() if any(k in l for k in STARTUP_KEYS)]}
        files["fingerprint.json"] = json.dumps(fp, indent=2)
        for sc in scenarios:
            if not ddosify:
                crosscheck_run(out, sc, levels, rounds, floor, mdir, seed)
                continue
            cfg = out / f"{sc}.json"
            cfg.write_text(json.dumps(ddosify_config(sc, model, levels, rounds, floor, mdir, seed, rates, seconds), indent=2))
            with (out / f"{sc}.ndjson").open("w") as so, (out / f"{sc}.err").open("w") as se:
                rc = subprocess.run(["ddosify", "run", "--config", str(cfg), "--json"], stdout=so, stderr=se).returncode
            (out / f"{sc}.rc").write_text(str(rc))
            subprocess.run(["ddosify", "report", str(out / f"{sc}.ndjson"), "-o", str(out / f"{sc}.html"),
                            "--title", f"{model} {engine} {sc} mtp={mtp} mbt={mbt}"], capture_output=True)
            (out / f"{sc}.metrics").write_text(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/metrics").read().decode())
            if crosscheck and engine == "vllm":
                crosscheck_run(out, sc, levels, rounds, floor, mdir, seed)
    finally:
        compiled.commit()
        proc.terminate()
        try:
            proc.wait(60)
        except subprocess.TimeoutExpired:
            proc.kill()
    for p in out.iterdir():
        if p.is_file():
            files.setdefault(p.name, p.read_bytes() if p.suffix == ".html" else p.read_text(errors="replace"))
    return files


@app.local_entrypoint()
def main(gpu: str = "H200", engine: str = "vllm", model: str = "Qwen/Qwen3.8-27B-FP8", mtp: int = 3, mbt: int = 32768,
         scenarios: str = "1k1k", levels: str = "1,8,32", rounds: int = 4, floor: int = 16, max_len: int = 40960,
         mem: float = 0.90, seed: int = 1, crosscheck: bool = False, ddosify: bool = True, label: str = "run",
         rates: str = "", seconds: int = 180, extra: str = ""):
    lv = [int(x) for x in levels.split(",")]
    rt = [float(x) for x in rates.split(",")] if rates else None
    fn = {"vllm": bench_vllm, "sglang": bench_sglang}[engine]
    files = fn.with_options(gpu=gpu).remote(model, mtp, mbt, scenarios.split(","), lv, rounds, floor, max_len, mem, seed, crosscheck, ddosify, rt, seconds, extra)
    dest = pathlib.Path(__file__).resolve().parent.parent / "runs" / "speedbench" / time.strftime("%Y%m%d-%H%M") / \
        f"{gpu.replace('!', '')}-{engine}-{model.split('/')[-1]}-mtp{mtp}-mbt{mbt}-{label}"
    dest.mkdir(parents=True, exist_ok=True)
    for name, body in files.items():
        (dest / name).write_bytes(body) if isinstance(body, bytes) else (dest / name).write_text(body)
    print(dest)
