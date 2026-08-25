# Qwen3.8-27B on a 32 GB GPU — where the context wall actually is (and how to pass it)

**What this is:** a field report from running Qwen3.8-27B (hybrid GDN/attention model) on a
single RTX 5090 32GB with 64 GB of system RAM. We hit the exact context limits SGLang
imposes on this model, measured them, tested the two "obvious" RAM workarounds
(`--cpu-offload-gb`, HiCache), and found the one configuration that actually serves
**256K-token context** on the same card. Every number below was measured on this hardware —
raw benchmark JSON in [`data/`](data/).

**Hardware:** 1× NVIDIA RTX 5090 32 GB, 64 GB DDR5, Linux, CUDA 12.9.
**Model:** `RadixArk/Qwen3.8-27B-NVFP4` (SGLang) / `unsloth/Qwen3.8-27B-GGUF` (llama.cpp).
**SGLang:** main branch (commit `effe0d14d2`, 2026-08). **llama.cpp:** b10453-era build.

---

## TL;DR

| Goal | Working config | Measured |
|---|---|---|
| Fastest single-stream decode, context ≤ ~48K | SGLang + DFlash2, SSM `bfloat16` | **158 tok/s**, 5.4 ms TPOT, 48,188-token KV pool |
| **Context 200K–256K** | llama.cpp + `--cache-ram -1` (KV in system RAM) | 256K ctx, ~147 tok/s with MTP |
| Use 64 GB RAM to extend SGLang context | ❌ **None of them work** | see [Why](#why-the-ram-workarounds-dont-extend-context) |

The one-sentence version: **on SGLang, the GDN state pool (not the KV cache) is the wall,
it lives in VRAM, and no RAM offload flag moves it. For long context on 32 GB, llama.cpp
with `--cache-ram -1` is the only path that works.**

---

## The wall: 16K → 48K tokens, and why

Boot SGLang with the cookbook **High-Throughput** recipe (SSM `float32`,
`--mamba-full-memory-ratio 10`) and ask the server:

```
max_total_num_tokens: 16278
```

That is the entire KV budget for the whole server. Any request whose
`input + output` exceeds it fails. On a hybrid GDN model like Qwen3.8-27B (48
linear-attention layers + 16 full-attention layers) the post-weight VRAM is split between:

1. **GDN state pool** — one ~78 MB (bf16) / ~154 MB (fp32) state slot per running request,
   multiplied by the number of buffer slots the radix-cache strategy demands.
2. **Paged attention KV pool** — the tokens you actually see as `max_total_num_tokens`.

The cookbook says it, and we measured it: **on a 32 GB card the state pool bounds you long
before the KV does.** Switching to the cookbook **Low-Latency** recipe (SSM `bfloat16`,
ratio `6.08`, `--mem-fraction-static 0.91`, `--chunked-prefill-size 1024`) gives the state
pool less of the budget and hands it to KV:

| Recipe (SGLang, DFlash2, NVFP4) | SSM dtype | ratio | mem-frac | `max_total_num_tokens` |
|---|---|---|---|---|
| High-Throughput | float32 | 10 | 0.895 | **16,278** |
| Low-Latency | bfloat16 | 6.08 | 0.91 | **48,188** |

Same card, same model, same draft — 3× the usable context from two flags. The Low-Latency
recipe is also faster in our bench (see [Benchmarks](#benchmarks)).

### Launch script (Low-Latency, validated)

```bash
# scripts/launch_sglang.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ulimit -l unlimited

python -m sglang.launch_server \
  --trust-remote-code \
  --model-path $HOME/models/Qwen3.8-27B-NVFP4 \
  --served-model-name qwen3.8-27b \
  --kv-cache-dtype fp8_e4m3 \
  --mem-fraction-static 0.91 \
  --attention-backend flashinfer \
  --max-running-requests 1 \
  --cuda-graph-max-bs 1 \
  --reasoning-parser qwen3 \
  --tool-call-parser qwen3_coder \
  --mamba-full-memory-ratio 6.08 \
  --host 0.0.0.0 --port 30000 \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path $HOME/models/Qwen3.8-27B-DFlash2 \
  --speculative-num-draft-tokens 8 \
  --chunked-prefill-size 1024 \
  --mamba-radix-cache-strategy extra_buffer \
  --mamba-ssm-dtype bfloat16
```

Notes:
- `--kv-cache-dtype fp8_e4m3` is what the checkpoint declares (`kv_cache_quant_algo: FP8`);
  `auto` resolves to it, but being explicit avoids surprises.
- `--max-running-requests 1` pins the validated single-stream envelope. To serve more
  concurrent requests you must raise it **and** re-derive `--mamba-full-memory-ratio` —
  the state pool, not the KV, runs out first (a third-party report on dual 3090s saw SGLang
  queue hard once the Mamba state cache admitted 5 live requests).
- Boot takes ~2–3 min (20 GB load + FlashInfer autotune + CUDA graphs).

---

## Why the RAM workarounds don't extend context

This is the part that cost us a day. If you have 64 GB of RAM next to a 32 GB GPU, the
obvious move is "put the overflow in RAM". SGLang has two RAM mechanisms. Neither does
what llama.cpp's `--cache-ram` does.

### 1. `--cpu-offload-gb N` — crashes at boot on hybrid GDN models (tested)

This flag offloads **model weights** (not KV) to system RAM. In theory: offload 32 GB of
weights → the freed VRAM becomes KV pool → 200K+ context. In practice, on Qwen3.8-27B:

```
File ".../sglang/srt/models/qwen3_5.py", line 2012, in load_weights
  weight_loader(param, loaded_weight)
File ".../sglang/srt/layers/layernorm.py", line 1073, in _weight_loader
  torch.add(param.data, 1.0, out=self.gemma_weight)
RuntimeError: Expected all tensors to be on the same device,
              but found at least two devices, cuda:0 and cpu!
```

The offloader moves parameters to CPU mid-load, but the GemmaRMSNorm loader keeps a
cross-device reference → hard crash during weight loading, before inference ever starts.
This matches upstream issue [sgl-project/sglang#20774](https://github.com/sgl-project/sglang/issues/20774)
(same class of failure on Qwen3.5 hybrid Mamba+MoE). **CPU weight offload is simply not
compatible with hybrid GDN/Mamba models as of 2026-08.**

Even if it worked: the V1 offloader re-copies offloaded weights to the GPU on **every
forward pass** (no prefetch/overlap). At ~64 GB/s PCIe that caps decode at roughly
`PCIe bandwidth / offloaded bytes ≈ 8 tok/s` for 8 GB offloaded. It exists to serve models
*too big for the GPU*, not to extend context of a model that already fits.

### 2. `--enable-hierarchical-cache` (HiCache) — a cache, not a memory extension

HiCache adds a host-RAM tier (and optional storage backend) under the radix cache. It is
designed for **prefix-cache hit rates** in multi-turn / multi-tenant serving: evicted
prefixes live in RAM and reload fast instead of being recomputed.

It does **not** let a single in-flight request exceed the device KV pool. The live KV of a
running request must be GPU-resident to be computed; the host tier is a second level of
cache, not the primary memory. (llama.cpp is the opposite architecture: with
`--cache-ram -1` the RAM *is* the KV memory and the GPU is a streaming window.)

So: HiCache will make your multi-turn chat faster (less recomputation), but a 56K-token
request to a server whose pool is 48K is still rejected with:

```
Input length (56038 tokens) exceeds the maximum allowed length (48182 tokens).
```

### The mental model

| | llama.cpp `--cache-ram -1` | SGLang (any RAM flag) |
|---|---|---|
| RAM's role | **primary KV memory** | secondary cache (HiCache) / weight parking (cpu-offload) |
| Live context location | RAM (GPU is a window) | **must fit in VRAM** |
| 200K single request | ✅ works | ❌ rejected at pool limit |

---

## The path that works: llama.cpp `--cache-ram -1` → 256K context

llama.cpp can put the KV cache in system RAM (`--cache-ram -1`). On this host (64 GB DDR5)
that serves **262,144-token context** for Qwen3.8-27B with the model weights still fully in
VRAM. It's the configuration we run in production for long-context workloads.

Minimal slot config (llama.cpp `config.ini` preset style):

```ini
[Qwen3.8-27B-GGUF:UD-Q5_K_XL]
hf-repo = unsloth/Qwen3.8-27B-GGUF:UD-Q5_K_XL
ctx-size = 262144
```

plus `--cache-ram -1` on the server command line.

Trade-off, measured on the same 5090:

| Engine | Spec | Decode (c1) | Context ceiling |
|---|---|---|---|
| SGLang + DFlash2 (Low-Latency) | DFLASH, 8 draft | **158 tok/s** (5.4 ms TPOT, accept 3.71) | **48,188 tokens** |
| llama.cpp + MTP | MTP, n=6, p-min 0.75 | ~147 tok/s | **262,144 tokens** |

SGLang is ~8% faster per token; llama.cpp gives you 5.4× the context. For agent-style
sessions that grow past ~48K tokens, llama.cpp is the only option on 32 GB.

> If you don't need 256K, don't pay the RAM-bandwidth tax for nothing: keep
> `ctx-size` as small as your workload allows. KV-in-RAM decode is bandwidth-bound; a
> 256K allocation costs more per token than a 32K one.

---

## Benchmarks

SGLang Low-Latency recipe, `sglang.bench_serving`, `--dataset-name random`,
ISL 8192 / OSL 1024, concurrency 1, 5 prompts, temperature 0.7 sampling:

| Metric | Value |
|---|---|
| Output throughput | **158.1 tok/s** (peak 394) |
| Mean / median TPOT | 5.41 / 5.51 ms |
| Mean / median TTFT | 346 / 459 ms |
| Accept length (DFlash2) | 3.71 |
| Input throughput | 2,722 tok/s |

Raw data: [`data/sglang_lowlatency_c1.json`](data/sglang_lowlatency_c1.json).

Long-context proof (same server): a 30,604-token unique prompt → 2 completion tokens,
3.7 s end-to-end, no OOM. The High-Throughput recipe (16K pool) OOM'd on the same request
class.

For reference, the cookbook's own 5090 numbers for this recipe are 4.92 ms median TPOT /
4.29 accept length; our 5.41 / 3.71 is consistent (different commit, different load).

### Methodology

- SGLang: `python -m sglang.bench_serving --backend sglang --random-input-len 8192
  --random-output-len 1024 --num-prompts 5 --max-concurrency 1`.
- KV pool size read from `GET /get_server_info` → `max_total_num_tokens`.
- Long-context test: hand-built ~30K-token unique prompt (random word+number tokens to
  defeat prefix caching), single request, `max_tokens=20`.
- llama.cpp MTP numbers: paired A/B runs on the same card, same build — see
  [qwen-mtp-tuning-guide](https://github.com/lyesrock/qwen-mtp-tuning-guide) for the full
  per-GPU dataset and probe tool.

### Pitfalls we hit (so you don't have to)

1. **`bench_serving --dataset-name random` caps at ~15,796 input tokens** regardless of
   `--random-input-len`. To test beyond that, send a hand-built prompt.
2. **`--mem-fraction-static` is per-SSM-dtype.** The cookbook's 0.945 (bf16, no spec) OOMs
   during FlashInfer autotune with DFlash2; the validated pins are 0.91 (bf16 + DFlash2)
   and 0.895 (fp32 + DFlash2).
3. **`--mamba-ssm-dtype bfloat16` halves the state pool** (~78 MB vs ~154 MB per slot) —
   the single biggest lever for KV headroom. Validate accuracy for your workload; it's a
   precision gate, not a free lunch.
4. **Switching inference engines while an agent/gateway is served by the old one kills
   your own session.** Gate any stop on "no active TCP connections to the port", and do
   stop+start as one atomic scripted step.
5. **NVFP4 + DFlash2 needs a recent SGLang** (≥ commit `1cf2b8c54`, PR #35496) or boot
   fails with `requires a dense FP16/BF16/FP32 target lm_head`.

---

## Related

- [qwen-mtp-tuning-guide](https://github.com/lyesrock/qwen-mtp-tuning-guide) — measured
  MTP speculative-decoding settings for Qwen 27B-class models on llama.cpp, per GPU class.
- [SGLang cookbook — Qwen3.8-27B](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3.8-27B)
  — official recipes and the Mamba-ratio calculator.
- [SGLang HiCache best practices](https://docs.sglang.io/docs/advanced_features/hicache_best_practices)
  — what HiCache is actually for (prefix-cache hit rates, not context extension).

## License

MIT — see [LICENSE](LICENSE).
