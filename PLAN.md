# `inkmax` Optimization Plan & Experiment Ledger

Zero-dependency **Zig `0.17.1` + Metal 4.0 (NAX)** inference engine for **Inkling 2 Mini** (`Inkling-2-Mini-oQ4e-mtp`) on **Apple M5 Ultra** (64 GPU cores, 30 CPU cores, 256 GiB unified RAM).

Methodology follows [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill): serialized GPU runs, warmup discarded, median + IQR over `>= 6` runs logged to [`ledger.jsonl`](./ledger.jsonl), and mandatory `200/200` lossless speculative equivalence (`d=0 == d=7 == auto`), Q4 KV needle retrieval, and `>4K` multi-chunk parity verified before accepting any optimization.

---

## Architecture & Key Optimizations Landed

1. **Zero-Dependency Zig `0.17.1` Core (`src/`):**
   - Pre-allocated unified-memory `StateArena` (`zero-malloc=on`, `max_batch = 2048`, `slide_cap = 4096`) throughout prefill, decode, speculative verify, and rollback.
   - Multi-threaded `pread` `safetensors` parser + page-aligned `15.14 GiB` `inkmax.weights` cache (schema v2 with pre-transposed `[1024, 16]` BF16 `rel_proj`) bound zero-copy via `newBufferWithBytesNoCopy` (**`311.2 ms` warm load**, **21.2× faster** than `oMLX 0.8.3`'s `6,600 ms`, skipping the `0.64 GB` vision tower).
   - Exact GPT-4o `o200k_base` `ByteLevel` BPE tokenizer (`199,998` vocab + `60` special tokens + `424,413` merges) and `chat_template.jinja` formatter (`src/tokenizer.zig`).
   - POSIX HTTP/1.1 + SSE OpenAI server (`GET /health`, `GET /v1/models`, `POST /v1/chat/completions` with `reasoning_content` / `content` stream splitting, `src/server.zig`).
2. **Slot-Parallel Decode MoE, Shared-Weight Verify & Deferred Rollback (`v6`):**
   - **Slot-Parallel Decode `W2` + Fused Ordered Sum/Conv (`ink_moe_w2_slot`, `ink_moe_w2_slot_affine`):** Maps `(output tile, row, slot)` across `576` threadgroups at `L=1`, shares NVFP4 `W2` weight loads across rows routed to the same expert during verification, and fuses ordered slot reduction + `mlp_conv` + residual, cutting `Rows=1` `MoE W2` from `2.45 → 1.13 ms` (**2.16×**) and `Rows=8` total CB from `28.48 → 21.07 ms` (**-26.0%**).
   - **Pre-Built Distinct-Expert Map (`ink_moe_decode_map`):** Replaces per-tile route rediscovery across 36 `W13` output tiles during `Rows=2..8` verify, cutting `Rows=8` `W13` from `10.53 → 8.49 ms` (synthetic) and `10.80 → 5.78 ms` on real model routing.
   - **Single-Dispatch Deferred Speculative Rollback (`ink_conv_rollback_batched`) & GPU-Timed `DepthController` (`src/dspark.zig`):** Collapses `192` per-rejection conv rollback dispatches + command-buffer sync wait into **1 dispatch** folded into the next forward CB, tracks per-depth Metal GPU cycle times and conditional per-position prefix survival with bounded `d=0` recovery probes, and preserves pending DSpark captures across consecutive plain steps.
   - **Two-Level Parallel LM-Head Softcap Argmax:** Cuts `LM Head` from `0.85 → 0.49 ms` across `Rows=1..2048` while preserving exact BF16 softcap and lowest-token-ID tie breaking.
3. **Metal 4.0 NAX Prefill Pipeline (`shaders/inkmax.metal`, `-std=metal4.0 -mmacosx-version-min=27.0`):**
   - **Exact Factored Q8 NAX GEMM + Hoisted Row-Major `xsum` Sidecar (`ink_qmm`, `ink_qmm_qkv_nax`):** Computes `[row, K/64]` FP32 activation sums once per input instead of up to `135×` across output tiles, cutting `Rows=2048` `Attn QMM` from `102.5 → 90.0 ms` (`Rows=512` `71.1 → 27.2 ms`, **2.62×** vs `v4`).
   - **Occupancy-Aware Mixed `BM=32/64` Double-Buffered NAX MoE (`ink_moe_build_tiles`, `ink_moe_w13_prefill`, `ink_moe_w2_prefill`):** Selects full `BM=64` tiles and `BM=32` tails from actual per-expert counts, pushing real prefill to **`3,853.7 tok/s`** @ 512 and **`5,379.7 tok/s`** @ 4,096.
   - **Zero-Redundancy `Q4`/`Q8` KV Prefill Staging (`ink_kv_unpack_bf16`) + Zero-SRAM `ink_relattn_nax_bf16`:** Expands bounded sliding/full KV spans once per visit into a reusable 16 MiB BF16 buffer and dispatches zero-SRAM `ink_relattn_nax_bf16` (falling back to 2-barrier split `Ks`/`Vs` `ink_relattn_nax_qkv` past `4,096` full keys), lifting `Q4` KV prefill needle speed from `3,380 → 3,757 tok/s` (`+11.2%`).
   - **Multi-Die Strip Convs, NAX Router/Loop-Gate & Zero-Spill AttnRes (`ink_short_conv_strip`, `ink_dual_kv_conv_strip`, `ink_moe_sum_conv_strip`, `ink_moe_route_logits_nax`):** 2-bank double-buffered `conv_states` + fused `moe_sum_slots + conv` + 2-pass streaming `pre_attn`/`mlp_prep`.
   - **GQA 3:1 + Row-Deterministic Split-K Decode Attention (`ink_relslots_splitk` + `ink_relslots_combine`):** Shares each BF16/Q8/Q4 K/V load and `rel_proj_t` row across 3 Q heads with `DIRECT=1` fast path (`n_keys <= 64`) and exact `metal::exp` determinism across `L=1` vs `L=2..8`.

---

## Experiment Ledger (`Apple M5 Ultra`, 6-Run Medians)

| Experiment | Load (`ms`) | Prefill 512 (`tok/s`) | Prefill 4K (`tok/s`) | Plain Decode `L=1` (`tok/s`) | Code + DSpark (`tok/s`) | Direct C Code (`tok/s`) | Prose + DSpark (`tok/s`) | Notes / Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `baseline-omlx-0.8.3` | `6,600.0` | — | `3,670.6` | `60.8` | `102.3` | `102.3` | `~85.0` | Reference Python + MLX server (`row_exact=True`). |
| `inkmax-v2` | `431.2` | `631.8` | `620.8` | `43.9` | `83.1` (`d=3`) | — | `60.9` | Initial verified single-CB Metal baseline (`200/200` parity). |
| `inkmax-v3` | `431.3` | `1,229.7` | `1,207.8` | `62.4` | `102.4` (`d=3`) | — | `89.4` | **KEEP:** 64-core coalesced `loop_gate`, `TG=512` `banded_attention`, 1-CB Draft+Verify, expert-bucketed MoE prefill. |
| `inkmax-v4` | `282.7` | `1,490.4` | `1,448.3` | `70.5` | `110.8` (`d=3`) | `116.3` | `87.5` | **KEEP:** Zero-barrier `M=1` `metal::precise::fma` QMM, super-fused `pre_attn_looped`, fused DSpark QKV+SwiGLU, byte-LUT MoE prefill. |
| `inkmax-v5` | `307.5` | `3,427.1` | `5,093.1` | `78.9` | `107.1` (`d=3`) | `125.1` | `96.0` | **KEEP:** Metal 4.0 NAX exact-factored Q8 QMM + NAX MoE + NAX attention + 2048-tok chunking + multi-die strip convs + zero-spill AttnRes + GQA 3:1 Split-K decode. |
| **`inkmax-v6`** | **`311.2`** *(21.2× vs oMLX)* | **`3,853.7`** *(+12.4% vs v5)* | **`5,379.7`** *(+46.6% vs oMLX; +5.6% vs v5)* | **`94.0`** *(+54.7% vs oMLX; +19.2% vs v5)* | **`123.1`** *(+20.3% vs oMLX; auto 119.4)* | **`149.0`** *(+45.7% vs oMLX; +19.1% vs v5)* | **`124.3`** *(+46.2% vs oMLX; +29.5% vs v5)* | **KEEP:** Slot-parallel decode `W2` + shared-row verify MoE (`-26%` Rows=8), 1-dispatch deferred rollback + GPU-timed `DepthController`, 16 MiB Q4/Q8 KV staging, hoisted Q8 `xsum`, occupancy-aware `BM=32/64` MoE tiles, parallel LM-head argmax. `15/15` tests + `200/200` bit-exact parity. |
