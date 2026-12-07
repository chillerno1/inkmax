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

## 3. Measured Hardware Stage Profile (`inkmax-v6`, 512 ctx, BF16 KV)

Measured via `./zig-out/bin/inkmax profile` using Metal hardware command-buffer timestamps (`GPUEndTime - GPUStartTime`):

| Batch `Rows` | Total Single-CB (`ms`) | `Attn QMM` (`ms`) | `MoE W13` (`ms`) | `MoE W2` (`ms`) | `Router` (`ms`) | `BandedAttn` (`ms`) | `LM Head` (`ms`) | `Norms+Conv+Gate` (`ms`) | `DSpark (d=7)` (`ms`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`1`** | **`10.237`** | `2.067` | **`1.764`** | **`1.131`** | `0.338` | **`1.039`** | **`0.487`** | `3.410` | `3.508` |
| **`4`** | **`14.816`** | `3.321` | **`4.313`** | **`2.343`** | `0.347` | **`1.013`** | **`0.863`** | `2.617` | — |
| **`8`** | **`21.073`** | `4.902` | **`8.487`** | **`4.142`** | `0.375` | **`1.334`** | **`1.302`** | `0.530` | — |
| **`512`** | **`126.813`** | **`27.152`** | **`46.243`** | **`22.584`** | `2.631` | **`8.214`** | **`0.498`** | `19.492` | — |
| **`2048`** | **`374.268`** | **`90.006`** | `121.703` | `57.456` | `3.379` | `35.015` | **`0.526`** | `66.183` | — |

### Key Takeaways from Hardware Telemetry
1. **Near-Roofline `Rows = 1` Decode (`10.237 ms` = `97.7 tok/s` raw GPU, `94.0 tok/s` end-to-end @ 512 ctx):**
   - `48× Attention QMM` (`1.3728 GB` Q8 weights + scales/biases across all 48 visits) runs in **`2.067 ms`** (`664 GB/s` sustained vs `772.8 GB/s` pure-read ceiling).
   - Slot-parallel `MoE W2` (`576` TGs + fused ordered slot-sum/conv/residual) cut `W2` **2.16×** (`2.448 → 1.131 ms`, `0.573 GB` @ **`507 GB/s`** vs `234 GB/s` in `v5`), while `W13` reads `1.147 GB` in **`1.764 ms`** (**`650 GB/s`**).
   - Two-level parallel LM-head softcap argmax cut `LM Head` (`0.4921 GB` Q8) from `0.849 → 0.487 ms` (**1.74×** faster, `>1,000 GB/s` effective with SLC/cache residency).
2. **Metal 4.0 NAX Prefill (`126.813 ms` @ 512 → `3,853.7 tok/s`; `374.268 ms` @ 2048 → `5,379.7 tok/s` @ 4,096 ctx):**
   - `2,048`-row MoE (`12.524 TFLOP` useful multiply-adds) executes in `179.2 ms` (**~`70 TFLOP/s` sustained**, ~80% of M5 Ultra's dense BF16 peak), and occupancy-aware mixed `BM=32/64` tiling eliminates zero-padded waste on skewed real-world routing.
   - Hoisted row-major `[row, K/64]` Q8 `xsum` sidecar cut `Rows=2048` `Attn QMM` (`5.292 TFLOP`) from `102.5 → 90.0 ms` (`58.8 TFLOP/s` effective on quantized Q8 GEMM).
   - 16 MiB reusable BF16 staging eliminates `3×` redundant per-GQA-head `Q4` KV unpacking on sliding visits and short full visits, raising `Q4` KV prefill needle throughput to **`3,757.3 tok/s`** (`+11.2%` vs `v5`).
3. **Single-Command-Buffer Speculative Cycle with Deferred Rollback & GPU-Timed Depth Control:**
   - Pre-built distinct-expert `W13`/`W2` weight sharing cut `Rows=8` verify CB by **-26.0%** (`28.48 → 21.07 ms`), while 1-dispatch deferred conv rollback (`192 → 1`) and GPU-timed conditional prefix-survival depth control push end-to-end speculative decoding to **`149.0 tok/s`** on direct C code (`+45.7%` vs `oMLX 0.8.3`), **`124.3 tok/s`** on prose (`+46.2%`), and **`123.1 tok/s`** (`119.4` auto) on C thinking code with **100% lossless (`200/200`) greedy equivalence**.
