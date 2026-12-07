# Hardware & Roofline Analysis — `inkmax` on Apple M5 Ultra

Methodology follows [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill): all ceilings and profiles are measured directly on an **Apple M5 Ultra** (64 GPU cores, 30 CPU cores, 256 GiB unified RAM) against exact checkpoint tensor sizes from `Inkling-2-Mini-oQ4e-mtp`.

---

## 1. Measured Hardware Baseline (Apple M5 Ultra)

- **SoC:** Apple M5 Ultra (64 GPU cores, 30 CPU cores, 256 GiB unified memory)
- **Measured Streaming R+W Bandwidth (8 GiB):** **1,058.1 GB/s** (`8.12 ms`)
- **Measured Pure Read-Only Bandwidth (4 GiB Metal `uint4`):** **772.8 GB/s** (`5.56 ms`)
- **Measured Dense Compute (`4096³` GEMM):** **88.04 TFLOP/s** BF16, **83.93 TFLOP/s** FP16

---

## 2. Exact Checkpoint & 1M-Context Memory Accounting (`Inkling-2-Mini-oQ4e-mtp`)

Architecture: `Inkling2LoopForConditionalGeneration` (`H = 2304`, `I = 1152`, `V = 201024` / `200058` unpadded, `24` physical layers with core layers `6..17` looped `3×` = **48 decoder visits** per forward pass; `8` full-attention visits + `40` sliding-window `W = 1024` visits; `128` routed experts, `top_k = 8`; layers `0..19` experts in `NVFP4 gs=16`, layers `20..23` experts in `Affine Q4 gs=64`; attention & `lm_head` in `Affine Q8 gs=64`).

- **Zero-Copy `inkmax.weights` Unified Memory Footprint:** **`15.14 GiB`** (backbone + DSpark Q8 + full-vocab Q4 draft head & folded Markov weights; pre-transposed `[1024, 16]` `rel_proj` in cache v2; `0.64 GB` vision tower stripped automatically).
- **1,048,576 (`1M`) Token KV Cache Footprint:**
  Only the **8 full-attention visits** scale with context length `S`; the **40 sliding-window visits** use fixed `4,096`-slot ring buffers (`0.18 GiB` in Q4, supporting `2,048`-token prefill chunks with zero wrap hazard):
  - **`Q4` KV (`group_size=32`):** `9,216 B/tok` across all 8 full visits → **`9.00 GiB` @ 1M tokens** (**`24.32 GiB` total with weights — zero spill on 256 GiB M5 Ultra!**)
  - **`Q8` KV (per-head):** `16,640 B/tok` → **`16.25 GiB` @ 1M tokens** (`31.71 GiB` total)
  - **`BF16` KV:** `32,768 B/tok` → **`32.00 GiB` @ 1M tokens** (`47.77 GiB` total)

---

## 3. Measured Hardware Stage Profile (`inkmax-v5`, 512 ctx, BF16 KV)

Measured via `./zig-out/bin/inkmax profile` using Metal hardware command-buffer timestamps (`GPUEndTime - GPUStartTime`):

| Batch `Rows` | Total Single-CB (`ms`) | `Attn QMM` (`ms`) | `MoE W13` (`ms`) | `MoE W2` (`ms`) | `Router` (`ms`) | `BandedAttn` (`ms`) | `LM Head` (`ms`) | `Norms+Conv+Gate` (`ms`) | `DSpark (d=7)` (`ms`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`1`** | **`12.232`** | **`2.057`** *(808 GB/s!)* | `1.861` | `2.448` | `0.335` | **`1.034`** | `0.849` | **`3.647`** | `3.503` |
| **`4`** | **`17.995`** | `3.291` | `5.240` | `2.945` | `0.344` | **`1.018`** | `1.178` | `3.979` | — |
| **`8`** | **`28.483`** | `4.911` | `10.496` | `4.893` | `0.366` | **`1.332`** | `1.593` | `4.893` | — |
| **`512`** | **`144.367`** | **`28.776`** | **`47.180`** | **`23.301`** | **`2.637`** | **`8.215`** | `0.866` | **`33.391`** | — |
| **`2048`** | **`394.670`** | **`102.479`** | **`120.765`** | **`57.304`** | **`3.375`** | **`34.915`** | `0.892` | **`74.939`** | — |

### Key Takeaways from Hardware Telemetry
1. **Near-Roofline `Rows = 1` Decode (`12.232 ms` = `81.8 tok/s` raw GPU, `78.9 tok/s` end-to-end @ 512 ctx):**
   - `48× Attention QMM` (`1.6628 GB` Q8 weights) executes in **`2.057 ms`** (`808 GB/s` effective with SLC reuse on looped visits), and `LM Head` (`0.4921 GB` Q8 + softcap + argmax) executes in **`0.849 ms`**.
   - Zero-spill streaming `pre_attn`/`mlp_prep` cut `Norms+Conv+Gate` from `4.661 ms -> 3.647 ms` (`-1.01 ms`), while GQA 3:1 Split-K cut `BandedAttn` from `1.430 ms -> 1.034 ms` (`-28%`) at `Rows=1` and `1.845 ms -> 1.332 ms` (`-28%`) at `Rows=8`.
2. **Metal 4.0 NAX Prefill (`394.670 ms` @ `Rows = 2048` → `5,093.1 tok/s` @ 4,096 ctx):**
   - Exact factored Q8 NAX (`bfloat(code)` + FP32 `sc`/`bi` + `xsum`) cuts `Attn QMM` **2.47×** (`71.08 -> 28.78 ms` @ 512) with zero quantization drift.
   - Double-buffered `Ws[2]` NAX MoE with dynamic `BM=32/64` tiling and register softcap SwiGLU cuts `MoE W13+W2` **2.34×** @ 512 (`164.97 -> 70.48 ms`) and scales to `44.5 ms` per 512 tokens at `Rows = 2048` (**3.71×** amortized speedup!).
   - Zero-SRAM `ink_relattn_nax_bf16` + 2-loop global split + pre-transposed `rel_proj_t` cuts `BandedAttn` **2.29×** (`18.79 -> 8.22 ms` @ 512).
3. **Zero-Sync Single-Command-Buffer Speculative Cycle:**
   - Encoding DSpark block drafting + on-GPU token stitching + 48-visit target verification inside one `MTLCommandBuffer` eliminates mid-cycle command-buffer round-trips, yielding **`125.1 tok/s`** on direct C code (`+22.3%` over `oMLX 0.8.3`) and **`96.0 tok/s`** on prose (`+12.9%`) with **100% lossless (`200/200`) greedy equivalence**.
