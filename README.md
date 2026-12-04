# llm-speed-bench

Serving-speed benchmarks of open LLMs on rented GPUs, measured the same way every time: the engine and the load
generator in one container, real text cut to exact token lengths, a closed-loop concurrency sweep for the Pareto
curve and an open-loop Poisson sweep for capacity at a latency target. Speed only, never quality.

## Results

| Date | Comparison | Card | Engines | Write-up |
|---|---|---|---|---|
| 2026-12-04 | Qwen4-35B-A3B vs Qwen3.8-27B (FP8) | 1x H200 | vLLM, SGLang | [Gurubase blog](https://gurubase.io/blog/2026/qwen4-35b-a3b-vs-qwen3-8-27b-h200-vllm-sglang-benchmark/) |

`results/<date>/results.csv` holds one row per measured point; `results/<date>/runs/<timestamp>/<run>/` holds, for every run,
the Ddosify config, the per-request log (`.ndjson`), the engine's `/metrics` after each scenario, the HTML report
and `fingerprint.json` (image digest, engine version, serve flags, GPU, driver).

## Method

- **Workloads**: 1k in / 1k out on English prose, source code and Turkish prose; 1k/8k; 8k/1k; 32k/1k. Prompts are
  cut from Wikipedia (`wikimedia/wikipedia`, CC BY-SA 4.0) and from permissively licensed files of
  `codeparrot/github-code-clean` (MIT, Apache-2.0, BSD, ISC only) to an exact length by each model's tokenizer.
  Output length is fixed with `max_tokens` and `ignore_eos`.
- **Sampling**: each model card's non-thinking recommendation, thinking off.
- **Closed loop**: 1, 2, 4, 8, 16, 32, 64, 128 concurrent requests, at least 4 rounds per level, after a warm-up.
- **Open loop**: Poisson arrivals at fixed rates, 180 s per rate, after a 60 s warm-up.
- **Per answer**: TTFT; TPOT = (end - first token) / (output tokens - 1); decode speed = output / (end - first token);
  end-to-end latency. **Per stage**: throughput = output tokens / (first send to last end), p50 and p99 over answers.
  A stage where more than 1% of requests failed is reported with its failure count and left out of charts.
- **SLO tiers** (MLPerf Inference rules): Conversational, TTFT p99 <= 2 s and TPOT p99 <= 100 ms; Interactive,
  500 ms and 30 ms.
- **Engines**: each model's own published recipe for the card, on one pinned image per engine shared by both models.
  `fingerprint.json` records every flag.

## Reproduce

Requires a [Modal](https://modal.com) account. The client is [Ddosify](https://github.com/getanteon/anteon) 2.4.0,
installed in the image.

```bash
pip install modal && modal setup
modal run bench/speedbench.py::corpus                  # English Wikipedia into a volume
modal run bench/speedbench.py::corpus --lang tr        # Turkish Wikipedia
modal run bench/speedbench.py::code_corpus             # permissively licensed source code

# Pareto sweep (closed loop)
modal run bench/speedbench.py --engine vllm --model Qwen/Qwen4-35B-A3B-FP8 --mtp 3 \
  --scenarios 1k1k,1k1k-code,1k1k-tr,8k1k,1k8k --levels 1,2,4,8,16,32,64,128 --label full
modal run bench/speedbench.py --engine sglang --model Qwen/Qwen4-35B-A3B-FP8 --mtp 3 \
  --scenarios 1k1k,8k1k,1k8k --levels 32,64,128 --label tuned128 \
  --extra "--max-running-requests 128 --cuda-graph-max-bs-decode 128"

# Capacity (open loop, Poisson)
modal run bench/speedbench.py --engine vllm --model Qwen/Qwen4-35B-A3B-FP8 --mtp 1 \
  --scenarios 1k1k --rates 3,4,5,6 --seconds 180 --label cap

# Tables and chart data
python3 bench/stages.py runs/speedbench/<run>/1k1k.ndjson
python3 bench/report.py runs/speedbench/* --csv results.csv            # your runs
python3 bench/report.py results/2026-12-04-qwen4-35b-a3b-h200/runs/* --csv check.csv   # ours
```

`--mtp 0` turns speculative decoding off; `--extra` passes flags beyond the recipe and the run's label should say
so. Runs land in `runs/speedbench/<timestamp>/<GPU>-<engine>-<model>-mtp<k>-mbt<n>-<label>/`.

## Licence

Code: Apache-2.0 (`LICENSE`). Measurement data under `results/`: CC BY 4.0 (`LICENSE-DATA`).
