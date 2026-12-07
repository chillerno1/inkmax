# `inkmax`

Zero-dependency **Zig `0.17.1` + Metal 4.0 (NAX)** inference engine for **Inkling 2 Mini** (`Inkling-2-Mini-oQ4e-mtp`), custom-built for **Apple M5 Ultra** (`64 GPU cores`, `30 CPU cores`, `256 GiB` unified RAM).

![inkmax v6 vs oMLX 0.8.3 Apple M5 Ultra Benchmark](./assets/benchmark.svg)

---

## Measured Performance (`Apple M5 Ultra`, 6-Run Medians, IQR `0.0–11.2`)

All benchmarks were executed serialized on an idle **Apple M5 Ultra** (`819 GB/s` peak / `772.8 GB/s` measured pure-read Metal bandwidth, `88.04 TFLOP/s` BF16 GEMM), discarding warmup and recording median + IQR across `6` runs in [`ledger.jsonl`](./ledger.jsonl) following [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill).

| Workload | `oMLX 0.8.3` | `inkmax-v3` | `inkmax-v4` | `inkmax-v5` | **`inkmax-v6`** | IQR | vs `oMLX 0.8.3` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Warm Model Startup** (`15.14 GiB` zero-copy `mmap`) | `6,600 ms` | `431.3 ms` | `282.7 ms` | `307.5 ms` | **`311.2 ms`** | — | **21.2× faster** |
| **Prefill @ 512** (`BF16` KV) | — | `1,229.7 tok/s` | `1,490.4 tok/s` | `3,427.1 tok/s` | **`3,853.7 tok/s`** | `11.2` | **2.59× over `v4`** |
| **Prefill @ 4096** (`BF16` KV) | `3,670.6 tok/s` | `1,207.8 tok/s` | `1,448.3 tok/s` | `5,093.1 tok/s` | **`5,379.7 tok/s`** | `4.4` | **+46.6%** *(3.71× over `v4`)* |
| **Plain Decode `L=1`** (`512 ctx`, `d=0`, no spec) | `60.8 tok/s` | `62.4 tok/s` | `70.5 tok/s` | `78.9 tok/s` | **`94.0 tok/s`** | `0.1` | **+54.7%** *(+19.2% over `v5`)* |
| **Structured C Code** (`direct, auto` DSpark) | `102.3 tok/s` | — | `116.3 tok/s` | `125.1 tok/s` | **`149.0 tok/s`** | `4.0` | **+45.7%** *(+19.1% over `v5`)* |
| **Prose / Thinking + DSpark** (`auto`, Q4 head) | `~85.0 tok/s` | `89.4 tok/s` | `87.5 tok/s` | `96.0 tok/s` | **`124.3 tok/s`** | `0.2` | **+46.2%** *(+29.5% over `v5`)* |
| **Code + DSpark** (`d=3` / `auto`, Q4 head) | `102.3 tok/s` | `102.4 tok/s` | `110.8 tok/s` | `107.1 tok/s` | **`123.1 tok/s`** *(119.4 auto)* | `0.1` | **+20.3%** *(+16.7% auto)* |
| **1M (`1,048,576`) Context Total RAM** (`Q4` KV) | — | `24.18 GiB` | `24.18 GiB` | `24.32 GiB` | **`24.32 GiB`** | — | **Zero spill on 256 GiB** |

---

## Hardware GPU Stage Breakdown (`inkmax profile`, `512 ctx`)

Measured directly from Metal command-buffer GPU hardware timestamps (`GPUEndTime - GPUStartTime`) across all **48 looped decoder visits** (`layers 0..5`, `3 × layers 6..17`, `layers 18..23`):

| Batch `Rows` | Single-CB Total (`ms`) | `Attn QMM` (`ms`) | `MoE W13` (`ms`) | `MoE W2` (`ms`) | `Router` (`ms`) | `BandedAttn` (`ms`) | `LM Head` (`ms`) | `Norms+Conv+Gate` (`ms`) | `DSpark (d=7)` (`ms`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`1`** | **`10.237`** | `2.067` | **`1.764`** | **`1.131`** | `0.338` | **`1.039`** | **`0.487`** | `3.410` | `3.508` |
| **`4`** | **`14.816`** | `3.321` | **`4.313`** | **`2.343`** | `0.347` | **`1.013`** | **`0.863`** | `2.617` | — |
| **`8`** | **`21.073`** | `4.902` | **`8.487`** | **`4.142`** | `0.375` | **`1.334`** | **`1.302`** | `0.530` | — |
| **`512`** | **`126.813`** | **`27.152`** | **`46.243`** | **`22.584`** | `2.631` | **`8.214`** | **`0.498`** | `19.492` | — |
| **`2048`** | **`374.268`** | **`90.006`** | `121.703` | `57.456` | `3.379` | `35.015` | **`0.526`** | `66.183` | — |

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

Every optimization clears `15/15` unit tests plus four strict end-to-end correctness gates:

1. **Reference Logit & Greedy Equivalence (`tests/golden_ref.json`):**
   - Exact 29-token `o200k_base` `ByteLevel` BPE match.
   - `Top-1 = 89431 ("391")`, `logit = 19.8510` vs MLX reference `19.6385` (`|diff| = 0.2126`, top-2 margin `8.83`), exact token sequence `[89431, 200010, 200006]` on both `d=0` and `d=5`.
2. **Lossless `200/200` Speculative Equivalence (`tests/golden_code.json`):**
   - **`200/200` bit-exact token parity** across `d=0 == d=7 == auto` (`metal::precise::fma` + ordered slot reduction + row-deterministic Split-K attention + bit-exact deferred rollback across all prefixes `0..7` in both conv banks).
3. **Long-Context (`> 2K` Tokens) `Q4` KV Needle Retrieval:**
   - Exact retrieval of `"739284"` across `2,526` prompt tokens (`> 2.4×` beyond the `1,024` sliding window) in `Q4` KV mode at **`3,757.3 tok/s`** prefill via reusable 16 MiB BF16 staging + `ink_relattn_nax_bf16`.
4. **`> 4K` Multi-Chunk Parity & Sliding Ring Wrap (`4,228` Tokens):**
   - Exact next-token match between `chunk = 512` and `chunk = 2048` (`99600 == 99600`) with exact needle retrieval `"582914"`, validating `slide_cap = 4096` ring wrap, 2-bank strip conv state handoff, and `relattn_nax` Loop 1 far keys past `dist = 1024`.

---

## Architecture Highlights

- **Zero External Dependencies (`Zig 0.17.1` + Metal 4.0 NAX):**
  - `src/safetensors.zig` & `src/weights.zig`: Multi-threaded `pread` shard loader + `inkmax.weights` (schema v2 with pre-transposed `[1024, 16]` `rel_proj`) page-aligned zero-copy `mmap` (`newBufferWithBytesNoCopy`), automatically stripping the `0.64 GB` vision tower in text mode.
  - `src/tokenizer.zig`: Full GPT-4o `o200k_base` regex + `ByteLevel` BPE (`199,998` base + `60` special tokens + `424,413` merges) and native Inkling 2 `chat_template.jinja` engine.
  - `src/metal_bridge.m` & `shaders/inkmax.metal`:
    - **Slot-Parallel Decode MoE & Shared-Weight Speculative Verify:** `ink_moe_decode_map`, `ink_moe_w13_act`, `ink_moe_w2_slot` (`72 → 576` TGs, NVFP4 weight reuse across matched verify rows), and fused ordered slot-sum + `mlp_conv` + residual cut `Rows=1` `MoE W2` **2.16×** (`2.45 → 1.13 ms`) and `Rows=8` total verify CB **-26.0%** (`28.48 → 21.07 ms`).
    - **Metal 4.0 NAX Prefill Pipeline (`2,048`-token chunks):** Hoisted row-major Q8 `xsum` sidecar (`ink_qmm`, 1-launch `ink_qmm_qkv_nax`), occupancy-aware mixed `BM=32/64` double-buffered `Ws[2]` NAX MoE with register-epilogue softcap SwiGLU, zero-SRAM NAX router & loop-gate projections, 16 MiB reusable BF16 staging for `Q4`/`Q8` KV prefill + 2-barrier split `Ks`/`Vs` on `>4K` full visits, and two-level parallel LM-head softcap argmax (`0.85 → 0.49 ms`).
    - **Multi-Die Strip Convolutions & Zero-Spill AttnRes:** `ink_short_conv_strip`, `ink_dual_kv_conv_strip`, and fused `ink_moe_sum_conv_strip` with 2-bank double-buffered conv states plus 2-pass streaming zero-spill `pre_attn`/`mlp_prep`.
    - **GQA 3:1 + Row-Deterministic Split-K Decode Attention (`ink_relslots_splitk` + `ink_relslots_combine`):** Shares each BF16/Q8/Q4 K/V load and `rel_proj_t` row across 3 Q heads with `DIRECT=1` single-launch fast path (`n_keys <= 64`) and exact `metal::exp` determinism across `L=1` vs `L=2..8`.
    - **Single-Command-Buffer Speculative Loop & Deferred Batched Rollback:** Entire **Deferred Rollback (`192 → 1` dispatch) + DSpark Draft + On-GPU Token Stitch + 48-Visit Target Verify + Parallel Softcap Argmax** runs inside one `MTLCommandBuffer` (`zero-malloc=on`).
  - `src/dspark.zig`: Adaptive `DepthController` using conditional per-position prefix survival and per-depth Metal GPU timestamp latencies (decoupled from client SSE emission) with bounded zero-depth recovery probes.
  - `src/server.zig`: Zero-allocation POSIX HTTP/1.1 + SSE OpenAI server (`/health`, `/v1/models`, `/v1/chat/completions` with live `reasoning_content` / `content` stream splitting, OpenAI `tools` / `tool_calls` support, and `/v1/token/encode` & `/tokenize` BPE endpoints).

See [`THEORY.md`](./THEORY.md) and [`PLAN.md`](./PLAN.md) for roofline derivations and the full hill-climb experiment log.

---

## Quickstart

Requires macOS 27+ (Metal 4.0 / Apple M5 NAX), Xcode Metal Toolchain (`xcrun metal`), `zig 0.17.1`, and local `Inkling-2-Mini-oQ4e-mtp` weights (pass `--model <dir>` or set `INKMAX_MODEL_DIR`).

```sh
zig build -Doptimize=ReleaseFast

# Run unit tests (15/15)
zig build test -Doptimize=ReleaseFast --summary all

# Verify BPE, reference logits, 200/200 speculative parity, Q4 KV needle, & >4K multi-chunk parity
./zig-out/bin/inkmax verify --model /path/to/Inkling-2-Mini-oQ4e-mtp

# Hardware GPU stage profiler (Rows = 1, 4, 8, 512, 2048)
./zig-out/bin/inkmax profile --model /path/to/Inkling-2-Mini-oQ4e-mtp

# Controlled 6-run median + IQR benchmark suite
./zig-out/bin/inkmax bench --runs 6 --tag inkmax-v6 --model /path/to/Inkling-2-Mini-oQ4e-mtp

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
