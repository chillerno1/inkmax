# `inkmax`

Zero-dependency **Zig `0.17.1` + Metal 3.2/4** inference engine for **Inkling 2 Mini** (`Inkling-2-Mini-oQ4e-mtp`), custom-built for **Apple M5 Ultra** (`64 GPU cores`, `30 CPU cores`, `256 GiB` unified RAM).

![inkmax v4 vs oMLX 0.8.3 Apple M5 Ultra Benchmark](./assets/benchmark.svg)

---

## Measured Performance (`Apple M5 Ultra`, 6-Run Medians, IQR `0.0–0.7`)

All benchmarks were executed serialized on an idle **Apple M5 Ultra** (`819 GB/s` peak / `772.8 GB/s` measured pure-read Metal bandwidth, `88.04 TFLOP/s` BF16 GEMM), discarding warmup and recording median + IQR across `6` runs in [`ledger.jsonl`](./ledger.jsonl) following [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill).

| Workload | `oMLX 0.8.3` | `inkmax-v2` | `inkmax-v3` | **`inkmax-v4`** | IQR | vs `oMLX 0.8.3` |
|---|---:|---:|---:|---:|---:|---:|
| **Warm Model Startup** (`15.14 GiB` zero-copy `mmap`) | `6,600 ms` | `431.2 ms` | `431.3 ms` | **`282.7 ms`** | — | **23.3× faster** |
| **Plain Decode `L=1`** (`512 ctx`, `d=0`, no spec) | `60.8 tok/s` | `43.9 tok/s` | `62.4 tok/s` | **`70.5 tok/s`** *(76.3 short-ctx)* | `0.0` | **+15.9% (+25.5% peak)** |
| **Structured C Code** (`direct, auto` DSpark) | `102.3 tok/s` | — | — | **`116.3 tok/s`** *(120.9 live SSE)* | `0.1` | **+13.7% (+18.2% SSE)** |
| **Code + DSpark** (`d=3`, full-vocab Q4 head) | `102.3 tok/s` | `83.1 tok/s` | `102.4 tok/s` | **`110.7 tok/s`** *(102.9 auto)* | `0.0` | **+8.3%** |
| **Prose / Thinking + DSpark** (`auto`, Q4 head) | `~85.0 tok/s` | `60.9 tok/s` | `89.4 tok/s` | **`87.5 – 94.8 tok/s`** | `0.0` | **+2.9% to +11.5%** |
| **Prefill @ 512** (`BF16` KV) | — | `631.8 tok/s` | `1,229.7 tok/s` | **`1,490.4 tok/s`** | `0.7` | **2.36× over `v2`** |
| **Prefill @ 4096** (`BF16` KV) | **`3,670.6 tok/s`** | `620.8 tok/s` | `1,207.8 tok/s` | **`1,448.3 tok/s`** | `0.1` | `-60.5%` *(2.33× over `v2`)* |
| **1M (`1,048,576`) Context Total RAM** (`Q4` KV) | — | `24.18 GiB` | `24.18 GiB` | **`24.18 GiB`** | — | **Zero spill on 256 GiB** |

---

## Hardware GPU Stage Breakdown (`inkmax profile`, `512 ctx`)

Measured directly from Metal command-buffer GPU hardware timestamps (`GPUEndTime - GPUStartTime`) across all **48 looped decoder visits** (`layers 0..5`, `3 × layers 6..17`, `layers 18..23`):

| Batch `Rows` | Single-CB Total (`ms`) | `Attn QMM` (`ms`) | `MoE W13` (`ms`) | `MoE W2` (`ms`) | `Router` (`ms`) | `BandedAttn` (`ms`) | `LM Head` (`ms`) | `Norms+Conv+Gate` (`ms`) | `DSpark (d=7)` (`ms`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`1`** | **`13.608`** | **`2.057`** *(808 GB/s)* | `1.853` | `2.444` | `0.335` | `1.430` | `0.827` | `4.661` | `3.480` |
| **`4`** | **`19.299`** | `3.277` | `5.232` | `2.932` | `0.346` | `1.317` | `1.085` | `5.111` | — |
| **`8`** | **`29.552`** | `4.807` | `10.532` | `4.921` | `0.370` | `1.845` | `1.508` | `5.570` | — |
| **`512`** | **`332.730`** | `71.077` | `109.749` | `55.224` | `4.321` | `18.786` | `0.882` | `72.690` | — |

---

## 1,048,576 (`1M`) Context Unified Memory Accounting

In Inkling 2 Mini's 48-visit looped hybrid schedule, **40 visits** use `W = 1,024` sliding-window attention (bounded in fixed `1,040`-slot ring buffers) and **only 8 visits** use full causal attention (`8 KV heads × 128 head_dim`):

| KV Cache Mode | Bytes / Token (8 Full Visits) | 1M Full KV (`1,048,576` tok) | 40× Sliding Ring KV | Model + DSpark Weights (`mmap`) | **Total 1M Footprint** |
|---|---:|---:|---:|---:|---:|
| **`Q4` (`gs=32`)** | `9,216 B` | **`9.00 GiB`** | `0.04 GiB` | `15.14 GiB` | **`24.18 GiB`** |
| **`Q8` (per-head)** | `16,640 B` | **`16.25 GiB`** | `0.07 GiB` | `15.14 GiB` | **`31.46 GiB`** |
| **`BF16`** | `32,768 B` | **`32.00 GiB`** | `0.13 GiB` | `15.14 GiB` | **`47.27 GiB`** |

---

## Numerical & Speculative Verification (`inkmax verify`)

Every optimization had to clear three strict correctness gates before benchmarking:

1. **Reference Logit & Greedy Equivalence (`tests/golden_ref.json`):**
   - Exact 29-token `o200k_base` `ByteLevel` BPE match.
   - `Top-1 = 89431 ("391")`, `logit = 19.3496` vs MLX reference `19.6385` (`|diff| = 0.2889`, top-2 margin `9.20`), exact token sequence `[89431, 200010, 200006]` on both `d=0` and `d=5`.
2. **Lossless `200/200` Speculative Equivalence (`tests/golden_code.json`):**
   - **`200/200` bit-exact token parity** across `d=0 == d=7 == auto` (`metal::precise::fma` guarantees zero fast-math FMA drift between single-row `M=1` decode and multi-row `M=2..8` speculative verification).
3. **Long-Context (`> 2K` Tokens) `Q4` KV Needle Retrieval:**
   - Exact retrieval of `"739284"` across `2,526` prompt tokens (`> 2.4×` beyond the `1,024` sliding window) in `Q4` KV mode at `1,374.2 tok/s` prefill.

---

## Architecture Highlights

- **Zero External Dependencies (`Zig 0.17.1` + Metal 3.2/4):**
  - `src/safetensors.zig` & `src/weights.zig`: Multi-threaded `pread` shard loader + `inkmax.weights` page-aligned zero-copy `mmap` (`newBufferWithBytesNoCopy`), automatically stripping the `0.64 GB` vision tower in text mode.
  - `src/tokenizer.zig`: Full GPT-4o `o200k_base` regex + `ByteLevel` BPE (`199,998` base + `60` special tokens + `424,413` merges) and native Inkling 2 `chat_template.jinja` engine.
  - `src/metal_bridge.m` & `shaders/inkmax.metal`: Single-`MTLCommandBuffer` / single-`MTLComputeCommandEncoder` execution for **DSpark Draft + On-GPU Token Stitch + 48-Visit Looped Target Verify + Softcap Argmax** (`zero-malloc=on`, zero mid-cycle CPU↔GPU sync).
  - `src/dspark.zig`: Adaptive `DepthController` with uniform relative-cost scaling over DSpark (`block = 8`, 3 bidirectional ring-attention layers + 256-TG parallel Markov RNN greedy head).
  - `src/server.zig`: Zero-allocation POSIX HTTP/1.1 + SSE OpenAI server (`/health`, `/v1/models`, `/v1/chat/completions` with live `reasoning_content` / `content` stream splitting, OpenAI `tools` / `tool_calls` support, and `/v1/token/encode` & `/tokenize` BPE endpoints).

See [`THEORY.md`](./THEORY.md) and [`PLAN.md`](./PLAN.md) for roofline derivations and the full hill-climb experiment log.

---

## Quickstart

Requires macOS 15+, Xcode Metal Toolchain (`xcrun metal`), `zig 0.17.1`, and local `Inkling-2-Mini-oQ4e-mtp` weights (defaults to `~/.omlx/models/Inkling-2-Mini-oQ4e-mtp` or pass `--model <dir>`).

```sh
zig build -Doptimize=ReleaseFast

# Run unit tests
zig build test --summary all

# Verify BPE, reference logits, 200/200 speculative parity, & Q4 KV needle retrieval
./zig-out/bin/inkmax verify --model ~/.omlx/models/Inkling-2-Mini-oQ4e-mtp

# Hardware GPU stage profiler (Rows = 1, 4, 8, 512)
./zig-out/bin/inkmax profile --model ~/.omlx/models/Inkling-2-Mini-oQ4e-mtp

# Controlled 6-run median + IQR benchmark suite
./zig-out/bin/inkmax bench --runs 6 --tag run-1 --model ~/.omlx/models/Inkling-2-Mini-oQ4e-mtp

# Interactive CLI generation
./zig-out/bin/inkmax run -p "Implement a 32-bit LSD radix sort in C99." --no-think

# Start the 1M-context Q4 KV OpenAI-compatible HTTP/1.1 + SSE server
./zig-out/bin/inkmax serve --port 8080 --ctx 1048576 --kv q4
```

### Example OpenAI Streaming SSE Request

```sh
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "inkling-2-mini",
    "messages": [{"role": "user", "content": "Write a lock-free SPSC ring buffer in C11."}],
    "reasoning_effort": "low",
    "max_tokens": 512,
    "stream": true
  }'
```
