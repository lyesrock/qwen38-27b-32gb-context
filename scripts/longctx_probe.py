#!/usr/bin/env python3
"""
Long-context probe for a running SGLang server.

Builds a ~N-token UNIQUE prompt (random word+number tokens defeat prefix caching)
and sends it as a single request. Proves the KV pool admits the request — the
High-Throughput recipe (16K pool) OOMs on this, the Low-Latency recipe (48K pool)
serves it.

Usage:
    python longctx_probe.py --base-url http://localhost:30000/v1 \
        --model qwen3.8-27b --target-tokens 30000
"""
import argparse
import json
import random
import time
import urllib.error
import urllib.request

BASE_WORDS = [
    "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota",
    "kappa", "lambda", "mu", "nu", "xi", "omicron", "pi", "rho", "sigma", "tau",
    "upsilon", "phi", "chi", "psi", "omega", "quantum", "vector", "matrix",
    "tensor", "gradient", "momentum", "entropy", "neuron", "cortex", "synapse",
    "axonal", "dendrite", "cognitive",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:30000/v1")
    ap.add_argument("--model", default="qwen3.8-27b")
    ap.add_argument("--target-tokens", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # Empirical: one "word123" token ≈ 4 tokens for this tokenizer.
    n_words = args.target_tokens // 4
    rng = random.Random(args.seed)
    text = " ".join(rng.choice(BASE_WORDS) + str(rng.randint(0, 999)) for _ in range(n_words))

    payload = {
        "model": args.model,
        "messages": [
            {"role": "system", "content": "You are a counter. Reply ONLY with the word OK."},
            {"role": "user", "content": text + "\n\nReply ONLY with the word OK."},
        ],
        "temperature": 0.0,
        "max_tokens": 20,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{args.base_url}/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            d = json.loads(r.read())
    except urllib.error.HTTPError as e:
        print(f"HTTP {e.code}: {e.read().decode()[:400]}")
        raise SystemExit(1)
    dt = time.time() - t0

    print(f"prompt_tokens:     {d['usage']['prompt_tokens']}")
    print(f"completion_tokens: {d['usage']['completion_tokens']}")
    print(f"reply:             {d['choices'][0]['message']['content'].strip()}")
    print(f"e2e:               {dt:.1f}s")


if __name__ == "__main__":
    main()
