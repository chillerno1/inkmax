# `inkmax` Optimization Plan & Experiment Ledger

Zero-dependency **Zig `0.17.1` + Metal 4.0 (NAX)** inference engine for **Inkling 2 Mini** (`Inkling-2-Mini-oQ4e-mtp`) on **Apple M5 Ultra** (64 GPU cores, 30 CPU cores, 256 GiB unified RAM).

Methodology follows [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill): serialized GPU runs, warmup discarded, median + IQR over `>= 6` runs logged to [`ledger.jsonl`](./ledger.jsonl), and mandatory `200/200` lossless speculative equivalence (`d=0 == d=7 == auto`), Q4 KV needle retrieval, and `>4K` multi-chunk parity verified before accepting any optimization.

---

## Architecture & Key Optimizations Landed

1. **Zero-Dependency Zig `0.17.1` Core (`src/`):**
   - Pre-allocated unified-memory `StateArena` (`zero-malloc=on`, `max_batch = 2048`, `slide_cap = 4096`) throughout prefill, decode, speculative verify, and rollback.
   - Multi-threaded `pread` `safetensors` parser + page-aligned `15.14 GiB` `inkmax.weights` cache (schema v2 with pre-transposed `[1024, 16]` BF16 `rel_proj`) bound zero-copy via `newBufferWithBytesNoCopy` (**`307.5 ms` warm load**, **21.5× faster** than `oMLX 0.8.3`'s `6,600 ms`, skipping the `0.64 GB` vision tower).
   - Exact GPT-4o `o200k_base` `ByteLevel` BPE tokenizer (`199,998` vocab + `60` special tokens + `424,413` merges) and `chat_template.jinja` formatter (`src/tokenizer.zig`).
   - POSIX HTTP/1.1 + SSE OpenAI server (`GET /health`, `GET /v1/models`, `POST /v1/chat/completions` with `reasoning_content` / `content` stream splitting, `src/server.zig`).
2. **Metal 4.0 NAX Prefill Pipeline (`shaders/inkmax.metal`, `-std=metal4.0 -mmacosx-version-min=27.0`):**
   - **Exact Factored Q8 NAX GEMM (`ink_qmm`, 1-launch `ink_qmm_qkv_nax`):** Stores exact integer codes `0..255` in `bfloat` `Ws[2]` and applies `sc`/`bi` + `xsum` in FP32 (zero BF16 weight-rounding drift), cutting `Rows=512` `Attn QMM` from `71.08 ms -> 28.78 ms` (`2.47×` faster).
   - **Double-Buffered NAX MoE Prefill (`ink_moe_build_tiles`, `ink_moe_w13_prefill`, `ink_moe_w2_prefill`):** Dynamic `BM=32/64` tiling + register-epilogue softcap SwiGLU (`0` `As`/`Cs` SRAM), cutting `Rows=512` `MoE W13+W2` from `164.97 ms -> 70.48 ms` (`2.34×` faster) and scaling to `5,093.1 tok/s` at `2,048`-token chunks.
   - **Multi-Die Strip Convs, NAX Router/Loop-Gate & Zero-Spill AttnRes (`ink_short_conv_strip`, `ink_dual_kv_conv_strip`, `ink_moe_sum_conv_strip`, `ink_moe_route_logits_nax`):** 2-bank double-buffered `conv_states` + fused `moe_sum_slots + conv` + 2-pass streaming `pre_attn`/`mlp_prep` cut `Rows=512` `Norms+Conv+Gate` from `72.69 ms -> 33.39 ms` (`2.18×`) and `Rows=1` from `4.66 ms -> 3.65 ms` (`-1.01 ms`).
   - **Zero-SRAM NAX Prefill Attention (`ink_relattn_nax_bf16`, 8 KiB `ink_relattn_nax_qkv`):** `BQ=64, BK=32, D=128` with 2-loop global split (`dist >= 1024` skips `rel_proj` loads and causal branches) + coalesced `bfloat4` pre-transposed `rel_proj_t`, cutting `Rows=512` `BandedAttn` from `18.79 ms -> 8.22 ms` (`2.29×`).
3. **Single-Command-Buffer Speculative Decode & GQA 3:1 Split-K Attention:**
   - **GQA 3:1 + Row-Deterministic Split-K Decode Attention (`ink_relslots_splitk` + `ink_relslots_combine`):** Shares each BF16/Q8/Q4 K/V load and `rel_proj_t` row across all 3 Q heads, precomputes only `[rel_lo..rel_hi]` biases per split, uses a `DIRECT=1` fast path (`n_keys <= 64`) and exact `metal::exp` determinism across `L=1` vs `L=2..8`, cutting `Rows=1` `BandedAttn` from `1.430 ms -> 1.034 ms` (`-28%`) and `Rows=8` from `1.845 ms -> 1.332 ms` (`-28%`).
   - **Zero-Barrier `M=1` + SRAM-Broadcast `M=2..8` QMM (`ink_qmm`, `ink_qmm_qkv_fused`):** Hits `2.057 ms` across all 48 attention projections at `Rows=1` (`808 GB/s` effective with SLC reuse) while `metal::precise::fma` guarantees **200/200 bit-exact parity**.
   - **Full-Vocab Q4 DSpark Block Drafter + Uniform Relative-Cost `DepthController` (`src/dspark.zig`):** Single-`MTLCommandBuffer` draft + verify + softcap argmax reaches **`78.9 tok/s`** plain `L=1`, **`96.0 tok/s`** prose, and **`125.1 tok/s`** direct C code.

---

## Experiment Ledger (`Apple M5 Ultra`, 6-Run Medians)

| Experiment | Load (`ms`) | Prefill 512 (`tok/s`) | Prefill 4K (`tok/s`) | Plain Decode `L=1` (`tok/s`) | Code + DSpark (`tok/s`) | Direct C Code (`tok/s`) | Prose + DSpark (`tok/s`) | Notes / Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `baseline-omlx-0.8.3` | `6,600.0` | — | `3,670.6` | `60.8` | `102.3` | `102.3` | `~85.0` | Reference Python + MLX server (`row_exact=True`). |
| `inkmax-v2` | `431.2` | `631.8` | `620.8` | `43.9` | `83.1` (`d=3`) | — | `60.9` | Initial verified single-CB Metal baseline (`200/200` parity). |
| `inkmax-v3` | `431.3` | `1,229.7` | `1,207.8` | `62.4` | `102.4` (`d=3`) | — | `89.4` | **KEEP:** 64-core coalesced `loop_gate`, `TG=512` `banded_attention`, 1-CB Draft+Verify, expert-bucketed MoE prefill. |
| `inkmax-v4` | `282.7` | `1,490.4` | `1,448.3` | `70.5` | `110.8` (`d=3`) | `116.3` | `87.5` | **KEEP:** Zero-barrier `M=1` `metal::precise::fma` QMM, super-fused `pre_attn_looped`, fused DSpark QKV+SwiGLU, byte-LUT MoE prefill. |
| **`inkmax-v5`** | **`307.5`** *(21.5× vs oMLX)* | **`3,427.1`** *(2.30× vs v4)* | **`5,093.1`** *(+38.8% vs oMLX; 3.52× vs v4)* | **`78.9`** *(+29.7% vs oMLX; +12.0% vs v4)* | **`107.1`** *(+4.7% vs oMLX)* | **`125.1`** *(+22.3% vs oMLX; +7.6% vs v4)* | **`96.0`** *(+12.9% vs oMLX; +9.8% vs v4)* | **KEEP:** Metal 4.0 NAX exact-factored Q8 QMM + NAX MoE + NAX attention + 2048-tok chunking + multi-die strip convs + zero-spill AttnRes + GQA 3:1 Split-K decode. Beats `oMLX 0.8.3` across every workload with `200/200` bit-exact parity and `>4K` multi-chunk parity. |
