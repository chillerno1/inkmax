# `inkmax`

Zero-dependency **Zig `0.17.1` + Metal 4.0 (NAX)** inference engine for **Inkling 2 Mini** (`Inkling-2-Mini-oQ4e-mtp`), custom-built for **Apple M5 Ultra** (`64 GPU cores`, `30 CPU cores`, `256 GiB` unified RAM).

![inkmax v5 vs oMLX 0.8.3 Apple M5 Ultra Benchmark](./assets/benchmark.svg)

---

## Measured Performance (`Apple M5 Ultra`, 6-Run Medians, IQR `0.0–12.3`)

All benchmarks were executed serialized on an idle **Apple M5 Ultra** (`819 GB/s` peak / `772.8 GB/s` measured pure-read Metal bandwidth, `88.04 TFLOP/s` BF16 GEMM), discarding warmup and recording median + IQR across `6` runs in [`ledger.jsonl`](./ledger.jsonl) following [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill).

| Workload | `oMLX 0.8.3` | `inkmax-v2` | `inkmax-v3` | `inkmax-v4` | **`inkmax-v5`** | IQR | vs `oMLX 0.8.3` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Warm Model Startup** (`15.14 GiB` zero-copy `mmap`) | `6,600 ms` | `431.2 ms` | `431.3 ms` | `282.7 ms` | **`307.5 ms`** | — | **21.5× faster** |
| **Prefill @ 512** (`BF16` KV) | — | `631.8 tok/s` | `1,229.7 tok/s` | `1,490.4 tok/s` | **`3,427.1 tok/s`** | `7.5` | **2.30× over `v4`** |
| **Prefill @ 4096** (`BF16` KV) | `3,670.6 tok/s` | `620.8 tok/s` | `1,207.8 tok/s` | `1,448.3 tok/s` | **`5,093.1 tok/s`** | `12.3` | **+38.8%** *(3.52× over `v4`)* |
| **Plain Decode `L=1`** (`512 ctx`, `d=0`, no spec) | `60.8 tok/s` | `43.9 tok/s` | `62.4 tok/s` | `70.5 tok/s` | **`78.9 tok/s`** | `0.1` | **+29.7%** *(+12.0% over `v4`)* |
| **Structured C Code** (`direct, auto` DSpark) | `102.3 tok/s` | — | — | `116.3 tok/s` | **`125.1 tok/s`** | `0.0` | **+22.3%** *(+7.6% over `v4`)* |
| **Code + DSpark** (`d=3`, full-vocab Q4 head) | `102.3 tok/s` | `83.1 tok/s` | `102.4 tok/s` | `110.8 tok/s` | **`107.1 tok/s`** | `0.1` | **+4.7%** |
| **Prose / Thinking + DSpark** (`auto`, Q4 head) | `~85.0 tok/s` | `60.9 tok/s` | `89.4 tok/s` | `87.5 tok/s` | **`96.0 tok/s`** | `0.1` | **+12.9%** *(+9.8% over `v4`)* |
| **1M (`1,048,576`) Context Total RAM** (`Q4` KV) | — | `24.18 GiB` | `24.18 GiB` | `24.18 GiB` | **`24.32 GiB`** | — | **Zero spill on 256 GiB** |

---

## Hardware GPU Stage Breakdown (`inkmax profile`, `512 ctx`)

Measured directly from Metal command-buffer GPU hardware timestamps (`GPUEndTime - GPUStartTime`) across all **48 looped decoder visits** (`layers 0..5`, `3 × layers 6..17`, `layers 18..23`):

| Batch `Rows` | Single-CB Total (`ms`) | `Attn QMM` (`ms`) | `MoE W13` (`ms`) | `MoE W2` (`ms`) | `Router` (`ms`) | `BandedAttn` (`ms`) | `LM Head` (`ms`) | `Norms+Conv+Gate` (`ms`) | `DSpark (d=7)` (`ms`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`1`** | **`12.232`** | **`2.057`** *(808 GB/s)* | `1.861` | `2.448` | `0.335` | **`1.034`** | `0.849` | **`3.647`** | `3.503` |
| **`4`** | **`17.995`** | `3.291` | `5.240` | `2.945` | `0.344` | **`1.018`** | `1.178` | `3.979` | — |
| **`8`** | **`28.483`** | `4.911` | `10.496` | `4.893` | `0.366` | **`1.332`** | `1.593` | `4.893` | — |
| **`512`** | **`144.367`** | **`28.776`** | **`47.180`** | **`23.301`** | **`2.637`** | **`8.215`** | `0.866` | **`33.391`** | — |
| **`2048`** | **`394.670`** | **`102.479`** | **`120.765`** | **`57.304`** | **`3.375`** | **`34.915`** | `0.892` | **`74.939`** | — |

---

## 1,048,576 (`1M`) Context Unified Memory Accounting

In Inkling 2 Mini's 48-visit looped hybrid schedule, **40 visits** use `W = 1,024` sliding-window attention (bounded in fixed `4,096`-slot ring buffers to support `2,048`-token prefill chunks without wrap hazards) and **only 8 visits** use full causal attention (`8 KV heads × 128 head_dim`):

| KV Cache Mode | Bytes / Token (8 Full Visits) | 1M Full KV (`1,048,576` tok) | 40× Sliding Ring KV (`4096`) | Model + DSpark Weights (`mmap`) | **Total 1M Footprint** |
|---|---:|---:|---:|---:|---:|
| **`Q4` (`gs=32`)** | `9,216 B` | **`9.00 GiB`** | `0.18 GiB` | `15.14 GiB` | **`24.32 GiB`** |
| **`Q8` (per-head)** | `16,640 B` | **`16.25 GiB`** | `0.32 GiB` | `15.14 GiB` | **`31.71 GiB`** |
| **`BF16`** | `32,768 B` | **`32.00 GiB`** | `0.63 GiB` | `15.14 GiB` | **`47.77 GiB`** |

---

## Numerical & Speculative Verification (`inkmax verify`)

Every optimization had to clear four strict correctness gates before benchmarking:

1. **Reference Logit & Greedy Equivalence (`tests/golden_ref.json`):**
   - Exact 29-token `o200k_base` `ByteLevel` BPE match.
   - `Top-1 = 89431 ("391")`, `logit = 19.8510` vs MLX reference `19.6385` (`|diff| = 0.2126`, top-2 margin `8.83`), exact token sequence `[89431, 200010, 200006]` on both `d=0` and `d=5`.
2. **Lossless `200/200` Speculative Equivalence (`tests/golden_code.json`):**
   - **`200/200` bit-exact token parity** across `d=0 == d=7 == auto` (`metal::precise::fma` + row-deterministic Split-K attention guarantee zero drift between single-row `M=1` decode and multi-row `M=2..8` speculative verification).
3. **Long-Context (`> 2K` Tokens) `Q4` KV Needle Retrieval:**
   - Exact retrieval of `"739284"` across `2,526` prompt tokens (`> 2.4×` beyond the `1,024` sliding window) in `Q4` KV mode at `3,380.1 tok/s` prefill via `ink_relattn_nax_qkv`.
4. **`> 4K` Multi-Chunk Parity & Sliding Ring Wrap (`4,228` Tokens):**
   - Exact next-token match between `chunk = 512` and `chunk = 2048` (`99600 == 99600`) with exact needle retrieval `"582914"`, validating `slide_cap = 4096` ring wrap, 2-bank strip conv state handoff, and `relattn_nax` Loop 1 far keys past `dist = 1024`.

---

## Architecture Highlights

- **Zero External Dependencies (`Zig 0.17.1` + Metal 4.0 NAX):**
  - `src/safetensors.zig` & `src/weights.zig`: Multi-threaded `pread` shard loader + `inkmax.weights` (schema v2 with pre-transposed `[1024, 16]` `rel_proj`) page-aligned zero-copy `mmap` (`newBufferWithBytesNoCopy`), automatically stripping the `0.64 GB` vision tower in text mode.
  - `src/tokenizer.zig`: Full GPT-4o `o200k_base` regex + `ByteLevel` BPE (`199,998` base + `60` special tokens + `424,413` merges) and native Inkling 2 `chat_template.jinja` engine.
  - `src/metal_bridge.m` & `shaders/inkmax.metal`:
    - **Metal 4.0 NAX Prefill Pipeline (`2,048`-token chunks):** Exact factored Q8 NAX GEMM (`ink_qmm`, 1-launch `ink_qmm_qkv_nax`), double-buffered `Ws[2]` NAX MoE with dynamic `BM=32/64` tiling and register-epilogue softcap SwiGLU (`ink_moe_build_tiles`, `ink_moe_w13_prefill`, `ink_moe_w2_prefill`), zero-SRAM NAX router & loop-gate projections, and zero-SRAM `ink_relattn_nax_bf16` / 8 KiB `ink_relattn_nax_qkv` with 2-loop global split.
    - **Multi-Die Strip Convolutions & Zero-Spill AttnRes:** `ink_short_conv_strip`, `ink_dual_kv_conv_strip`, and fused `ink_moe_sum_conv_strip` with 2-bank double-buffered conv states plus 2-pass streaming zero-spill `pre_attn`/`mlp_prep`.
    - **GQA 3:1 + Row-Deterministic Split-K Decode Attention (`ink_relslots_splitk` + `ink_relslots_combine`):** Shares each BF16/Q8/Q4 K/V load and `rel_proj_t` row across 3 Q heads with `DIRECT=1` single-launch fast path (`n_keys <= 64`) and bit-exact speculative parity.
    - **Single-Command-Buffer Speculative Loop:** Entire **DSpark Draft + On-GPU Token Stitch + 48-Visit Looped Target Verify + Softcap Argmax** runs inside **one** `MTLCommandBuffer` / **one** `MTLComputeCommandEncoder` (`zero-malloc=on`).
  - `src/dspark.zig`: Adaptive `DepthController` with uniform relative-cost scaling over DSpark (`block = 8`, 3 bidirectional ring-attention layers + 256-TG parallel Markov RNN greedy head).
  - `src/server.zig`: Zero-allocation POSIX HTTP/1.1 + SSE OpenAI server (`/health`, `/v1/models`, `/v1/chat/completions` with live `reasoning_content` / `content` stream splitting, OpenAI `tools` / `tool_calls` support, and `/v1/token/encode` & `/tokenize` BPE endpoints).

See [`THEORY.md`](./THEORY.md) and [`PLAN.md`](./PLAN.md) for roofline derivations and the full hill-climb experiment log.

---

## Quickstart

Requires macOS 27+ (Metal 4.0 / Apple M5 NAX), Xcode Metal Toolchain (`xcrun metal`), `zig 0.17.1`, and local `Inkling-2-Mini-oQ4e-mtp` weights (pass `--model <dir>` or set `INKMAX_MODEL_DIR`).

```sh
zig build -Doptimize=ReleaseFast

# Run unit tests
zig build test -Doptimize=ReleaseFast --summary all

# Verify BPE, reference logits, 200/200 speculative parity, Q4 KV needle, & >4K multi-chunk parity
./zig-out/bin/inkmax verify --model /path/to/Inkling-2-Mini-oQ4e-mtp

# Hardware GPU stage profiler (Rows = 1, 4, 8, 512, 2048)
./zig-out/bin/inkmax profile --model /path/to/Inkling-2-Mini-oQ4e-mtp

# Controlled 6-run median + IQR benchmark suite
./zig-out/bin/inkmax bench --runs 6 --tag inkmax-v5 --model /path/to/Inkling-2-Mini-oQ4e-mtp

# Interactive CLI generation
./zig-out/bin/inkmax run --model /path/to/Inkling-2-Mini-oQ4e-mtp -p "Implement a 32-bit LSD radix sort in C99." --no-think

# Start the 1M-context Q4 KV OpenAI-compatible HTTP/1.1 + SSE server
./zig-out/bin/inkmax serve --model /path/to/Inkling-2-Mini-oQ4e-mtp --port 8080 --ctx 1048576 --kv q4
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
