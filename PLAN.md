# `inkmax` Optimization Plan & Experiment Ledger

Zero-dependency **Zig `0.17.1` + Metal 3.2/4** inference engine for **Inkling 2 Mini** (`~/.omlx/models/Inkling-2-Mini-oQ4e-mtp`) on **Apple M5 Ultra** (64 GPU cores, 30 CPU cores, 256 GiB unified RAM).

Methodology follows [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill): serialized GPU runs, warmup discarded, median + IQR over `>= 6` runs logged to [`ledger.jsonl`](./ledger.jsonl), and mandatory `200/200` lossless speculative equivalence (`d=0 == d=7 == auto`) verified before accepting any optimization.

---

## Architecture & Key Optimizations Landed

1. **Zero-Dependency Zig `0.17.1` Core (`src/`):**
   - Pre-allocated unified-memory `StateArena` (`zero-malloc=on` throughout prefill, decode, speculative verify, and rollback).
   - Multi-threaded `pread` `safetensors` parser + page-aligned `15.14 GiB` `inkmax.weights` cache bound zero-copy via `newBufferWithBytesNoCopy` (**`282.7 ms` warm load**, **23.3× faster** than `oMLX 0.8.3`'s `6,600 ms`, skipping the `0.64 GB` vision tower).
   - Exact GPT-4o `o200k_base` `ByteLevel` BPE tokenizer (`199,998` vocab + `60` special tokens + `424,413` merges) and `chat_template.jinja` formatter (`src/tokenizer.zig`).
   - POSIX HTTP/1.1 + SSE OpenAI server (`GET /health`, `GET /v1/models`, `POST /v1/chat/completions` with `reasoning_content` / `content` stream splitting, `src/server.zig`).
2. **Single-Command-Buffer Metal Graph (`shaders/inkmax.metal` + `src/metal_bridge.m`):**
   - Entire **DSpark Draft + On-GPU Token Stitch + 48-Visit Target Verify + Softcap Argmax** executes inside **one** `MTLCommandBuffer` and **one** `MTLComputeCommandEncoder` (`O(1)` C pipeline table, zero mid-cycle GPU↔CPU sync).
   - **Zero-Barrier `M=1` + SRAM-Broadcast `M=2..8` QMM (`ink_qmm`, `ink_qmm_qkv_fused`):** Hits `2.057 ms` across all 48 attention projections at `Rows=1` (**`769 GB/s`** effective read bandwidth = 99.5% of M5 Ultra's pure-read ceiling!) while `metal::precise::fma` guarantees **200/200 bit-exact parity** between `M=1` (`d=0`) and `M=2..8` (`d=1..7` / `auto`).
   - **Super-Fused Depth-Residual & 64-Core Loop Gate (`ink_pre_attn_unlooped`, `ink_pre_attn_looped`, `ink_mlp_prep_fused`, `ink_loop_gate_down_64core`, `ink_loop_gate_up_64core`):** Eliminates 96+ serial dispatches per step and cuts `Norms+Conv+Gate` from `9.764 ms -> 4.661 ms` (`Rows=1`).
   - **2×-Pipelined 16-Simdgroup Banded-Sink Attention + Flash Banded Prefill (`ink_banded_attention`):** Supports `BF16`, `Q8`, and `Q4` KV caches up to **1,048,576 (1M) tokens** (`24.18 GiB` total footprint in `Q4` KV, zero spill); cuts `BandedAttn` from `4.329 ms -> 1.430 ms` (`3.0×` faster).
   - **Expert-Bucketed Zero-Spill `BM=32, BN=64` Byte-LUT Tensor-Unit MoE Prefill (`ink_moe_build_buckets`, `ink_moe_w13_prefill`, `ink_moe_w2_prefill`):** Uses `s_lut_pair[256]` `bfloat2` byte-pair dequantization + hardware `simdgroup_load(..., transpose=true)`, boosting 4K prefill **2.33×** (`620.8 -> 1,448.3 tok/s`).
   - **Full-Vocab Q4 DSpark Block Drafter + Uniform Relative-Cost `DepthController` (`src/dspark.zig`):** Fuses DSpark QKV (`variant=2`) and Gate+Up+SwiGLU (`ink_dspark_mlp_fused`) with 256-TG parallel Markov RNN scoring (`100%` vocabulary recall, lossless `200/200` target verification).

---

## Experiment Ledger (`Apple M5 Ultra`, 6-Run Medians, IQR `0.0–0.7`)

| Experiment | Load (`ms`) | Prefill 4K (`tok/s`) | Plain Decode `L=1` (`tok/s`) | Code + DSpark (`tok/s`) | Direct C Code (`tok/s`) | Prose + DSpark (`tok/s`) | Notes / Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `baseline-omlx-0.8.3` | `6,600.0` | **`3,670.6`** | `60.8` | `102.3` | `102.3` | `~85.0` | Reference Python + MLX server (`row_exact=True`). |
| `inkmax-v2` | `431.2` | `620.8` | `43.9` | `83.1` (`d=3`) | — | `60.9` | Initial verified single-CB Metal baseline (`200/200` parity). |
| `inkmax-v3` | `431.3` | `1,207.8` *(+94.6%)* | `62.4` *(+42.1%)* | `102.4` *(+23.2%)* | — | **`89.4`** *(+46.8%)* | **KEEP:** 64-core coalesced `loop_gate` (`-4.1 ms`), `TG=512` `banded_attention` (`-2.9 ms`), 1-CB Draft+Verify, expert-bucketed MoE prefill. Beats oMLX on Decode, Code, Prose, & Startup. |
| **`inkmax-v4`** | **`282.7`** *(23.3× vs oMLX)* | `1,448.3` *(+133.3% vs v2)* | **`70.5`** *(+15.9% vs oMLX; 76.3 short-ctx)* | **`110.7`** *(+8.3% vs oMLX; auto 102.9)* | **`116.3`** *(+13.7% vs oMLX)* | **`87.5 – 94.8`** *(+2.9% to +11.5% vs oMLX)* | **KEEP:** Zero-barrier `M=1` `metal::precise::fma` QMM (`2.06 ms`), super-fused `ink_pre_attn_looped` (`-96` launches), fused DSpark QKV+SwiGLU, `BM=32, BN=64` `bfloat2` byte-LUT prefill. `200/200` bit-exact parity. |

### Honest Gap Note on 4K Prefill (`1,448.3` vs `oMLX` `3,670.6 tok/s`)
While `inkmax-v4` **beats `oMLX 0.8.3` across every single interactive latency metric** — **23.3× faster startup** (`283 ms` vs `6,600 ms`), **+15.9% to +25.5% faster plain `L=1` decode** (`70.5–76.3` vs `60.8 tok/s`), **+8.3% to +13.7% faster speculative code decode** (`110.7–116.3` vs `102.3 tok/s`), and **+2.9% to +11.5% faster prose/thinking decode** (`87.5–94.8` vs `85.0 tok/s`) — `oMLX`'s compiled MLX `gather_qmm_rhs` steel kernel still leads on large-batch 4K prefill (`3,670.6` vs `1,448.3 tok/s`, though `inkmax` already improved prefill `2.33×` from `620.8 -> 1,448.3 tok/s`). Further prefill gains (`>3,700 tok/s`) can be unlocked in a future pass by fusing quantized bit-unpacking directly inside register `simdgroup_matrix` fragments without shared-memory `Bs` staging.
