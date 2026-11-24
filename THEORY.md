# Hardware & Roofline Analysis — `inkmax` on Apple M5 Ultra

Methodology follows [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill): all ceilings and profiles are measured directly on an **Apple M5 Ultra** (64 GPU cores, 30 CPU cores, 256 GiB unified RAM) against exact checkpoint tensor sizes from `~/.omlx/models/Inkling-2-Mini-oQ4e-mtp`.

---

## 1. Measured Hardware Baseline (Apple M5 Ultra)

- **SoC:** Apple M5 Ultra (`Mac17,15`, 64 GPU cores, 30 CPU cores, 256 GiB unified memory)
- **Measured Streaming R+W Bandwidth (8 GiB):** **1,058.1 GB/s** (`8.12 ms`)
- **Measured Pure Read-Only Bandwidth (4 GiB Metal `uint4`):** **772.8 GB/s** (`5.56 ms`)
- **Measured Dense Compute (`4096³` GEMM):** **88.04 TFLOP/s** BF16, **83.93 TFLOP/s** FP16

---

## 2. Exact Checkpoint & 1M-Context Memory Accounting (`Inkling-2-Mini-oQ4e-mtp`)

Architecture: `Inkling2LoopForConditionalGeneration` (`H = 2304`, `I = 1152`, `V = 201024` / `200058` unpadded, `24` physical layers with core layers `6..17` looped `3×` = **48 decoder visits** per forward pass; `8` full-attention visits + `40` sliding-window `W = 1024` visits; `128` routed experts, `top_k = 8`; layers `0..19` experts in `NVFP4 gs=16`, layers `20..23` experts in `Affine Q4 gs=64`; attention & `lm_head` in `Affine Q8 gs=64`).

- **Zero-Copy `inkmax.weights` Unified Memory Footprint:** **`15.14 GiB`** (backbone + DSpark Q8 + full-vocab Q4 draft head & folded Markov weights; `0.64 GB` vision tower stripped automatically).
- **1,048,576 (`1M`) Token KV Cache Footprint:**
  Only the **8 full-attention visits** scale with context length `S`; the **40 sliding-window visits** use fixed `1,040`-slot ring buffers (`0.04 GiB` in Q4):
  - **`Q4` KV (`group_size=32`):** `9,216 B/tok` across all 8 full visits → **`9.00 GiB` @ 1M tokens** (**`24.18 GiB` total with weights — zero spill on 256 GiB M5 Ultra!**)
  - **`Q8` KV (per-head):** `16,640 B/tok` → **`16.25 GiB` @ 1M tokens** (`31.46 GiB` total)
  - **`BF16` KV:** `32,768 B/tok` → **`32.00 GiB` @ 1M tokens** (`47.30 GiB` total)

---

## 3. Measured Hardware Stage Profile (`inkmax-v4`, 512 ctx, BF16 KV)

Measured via `./zig-out/bin/inkmax profile` using Metal hardware command-buffer timestamps (`GPUEndTime - GPUStartTime`):

| Batch `Rows` | Total Single-CB (`ms`) | `Attn QMM` (`ms`) | `MoE W13` (`ms`) | `MoE W2` (`ms`) | `Router` (`ms`) | `BandedAttn` (`ms`) | `LM Head` (`ms`) | `Norms+Conv+Gate` (`ms`) | `DSpark (d=7)` (`ms`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`1`** | **`13.608`** | **`2.057`** *(808 GB/s!)* | `1.853` | `2.444` | `0.335` | `1.430` | `0.827` | `4.661` | `3.480` |
| **`4`** | **`19.299`** | `3.277` | `5.232` | `2.932` | `0.346` | `1.317` | `1.085` | `5.111` | — |
| **`8`** | **`29.552`** | `4.807` | `10.532` | `4.921` | `0.370` | `1.845` | `1.508` | `5.570` | — |
| **`512`** | **`332.730`** | `71.077` | `109.749` | `55.224` | `4.321` | `18.786` | `0.882` | `72.690` | — |

### Key Takeaways from Hardware Telemetry
1. **Near-Roofline `Rows = 1` Quantized GEMV:**
   - `48× Attention QMM` (`1.6628 GB` Q8 weights) executes in **`2.057 ms`** (`808 GB/s` effective with SLC reuse on looped visits), and `LM Head` (`0.4921 GB` Q8 + softcap + argmax) executes in **`0.827 ms`**.
   - Sum of all `Rows = 1` weight GEMVs (`Attn + MoE + Router + LM Head`) = **`7.516 ms`**, and non-matmul graph execution (`Norms+Conv+Gate + BandedAttn`) was cut from `oMLX`'s `8.46 ms` down to **`6.09 ms`** (`13.608 ms` total = `73.5 tok/s` @ 512 ctx, `76.3 tok/s` short ctx).
2. **Zero-Sync Single-Command-Buffer Speculative Cycle:**
   - Encoding DSpark block drafting + on-GPU token stitching + 48-visit target verification inside one `MTLCommandBuffer` eliminates mid-cycle command-buffer round-trips, yielding **`110.7 – 116.3 tok/s`** on C code (`+8.3%` to `+13.7%` over `oMLX 0.8.3`) with **100% lossless (`200/200`) greedy equivalence**.
