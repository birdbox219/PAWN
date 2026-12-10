# 📊 PAWN Engine (Phase 1) — Verified Benchmarks & Technical Methodology (RTX 4060 8 GB, Windows 11)

All benchmarks in this repository were measured live on real consumer hardware — **zero synthetic extrapolation**.

---

## 1. Test System Specification
- **Laptop:** Lenovo LOQ 15IRX9 (`83DV`), Windows 11 Pro (Build 26100), Balanced Power Plan
- **GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (`sm_89` Ada Lovelace, **8,188 MiB GDDR6**, 256 GB/s, 115 W max TGP, Resizable BAR enabled, Driver `580.88`)
- **Display Mode:** **dGPU-only MUX** (Intel iGPU disabled) + **NVIDIA Overlay ON** → Windows DWM + active desktop apps consume ~760–1,195 MiB VRAM, leaving **~6,760–7,400 MiB usable VRAM** (worst-case real-world 8 GB scenario).
- **CPU & RAM:** Intel Core i7-13650HX (6P+8E, AVX2 + AVX-VNNI), 32 GB DDR5-4800 (2×16 GB, ~50–55 GB/s sustained).
- **Reference Dense Model:** `Qwen3.5-9B` hybrid architecture (`32` target layers + `1` MTP layer, `Q4_K_M`, `5.48 GiB`, `full_attention_interval = 4`, `head_count_kv = 4`, `head_dim = 256`).
- **VRAM Telemetry:** Measured directly via Windows Performance Counters (`\GPU Process Memory(pid_*)\Dedicated Usage` and `Shared Usage`) + `nvidia-smi`.

---

## 2. The Two Silent 8 GB Killers We Fixed

### Killer #1: Stock `llama.cpp` 1,024 MiB F16 Prefill Scratch at 256K
In stock `llama.cpp`, FlashAttention routes prefill (`Q->ne[1] > 2`) to `MMA_F16`, forcing `need_f16_K/V = true`:
- **Stock CUDA @ 256K `q4_0`:** Compute buffer = **`1,104 MiB`** → forces `-ngl 24` (`~20 tok/s`).
- **With `GGML_CUDA_FA_NO_F16_DEQUANT=1`:** Compute buffer = **`193 MiB`** (**−911 MiB saved** at 256K; **−4,086 MiB saved** at 1M!).

### Killer #2: Unquantized F16 MTP Draft KV + Silent Windows WDDM Spillover
When running `--spec-type draft-mtp` without explicit `-ctkd` / `-ctvd`, `llama-server` leaves the MTP draft KV cache as **uncompressed `F16`** (`+512 MiB` @ 128K, `+1,024 MiB` @ 256K).
- **Before fix (`fast-128k` spilling `448 MiB` into Windows Shared GPU RAM):**
  - Prompt eval: `17.60 tok/s` (112 seconds for 1,978 tokens!)
  - Decode: `18.35 → 12.80 tok/s`
- **After `-ctkd q4_0 -ctvd q4_0` + `--spec-draft-n-ubatch 64` + Auto-WDDM-Guard (`0 MiB` spill):**
  - Prompt eval: **`556–997 tok/s`** (**31×–56× faster!**)
  - Decode: **`64.72 tok/s`** standard (**3.5×–5× faster!**), **`56.7 tok/s`** sustained across a real **19,753-token** generation run!

---

## 3. Complete Live Benchmark Matrix

### A. Speculative `ngram-mod` Stacking (Real Python Refactoring Task, 128K `q4_0`)

| Configuration | Dedicated VRAM | Extra VRAM | Prompt Eval (`pp`) | Decode (`tg`) | Draft Accepted |
|---|---:|---:|---:|---:|---:|
| `draft-mtp` only (`n=2`) | `6,713 MiB` | baseline | `996.5 t/s` | `71.24 tok/s` | `173 / 176` |
| **`ngram-mod,draft-mtp` (`match=16, min=16, max=32`)** | **`6,713 MiB`** | **`+0.0 MiB`** | **`997.4 t/s`** | **`172.08 tok/s` (2.42×)** | **`231 / 268`** |
| `ngram-mod` alone (MTP OFF — simulates non-MTP 9B) | `6,193 MiB` | `−520 MiB` | `1,257.6 t/s` | **`119.32 tok/s`** | `189 / 224` |

### B. Full Context Scaling Matrix (4K → 384K on 8 GB VRAM)

| Profile | Backend | Context | KV Type | Dedicated VRAM | FFN Offload | Prefill (`pp`) | Decode (`tg`) | 22.5K NIAH Accuracy |
|---|---|---:|---|---:|---:|---:|---:|---|
| Vulkan baseline | `build-vulkan` | `4,096` | `f16` | — | 0 | `2,075 t/s` | `40.21 tok/s` | — |
| `agent-64k` | `build-cuda` | `65,536` | `q4_0` | `6,078 MiB` | `0` (100% GPU) | `~900+ t/s` | `~65 / 172 tok/s` | — |
| `turbo-64k` | `build-cuda` | `65,536` | `q8_0` | `6,654 MiB` | `0` (100% GPU) | `~850+ t/s` | `~63+ tok/s` | — |
| **`fast-128k`** | `build-cuda` | `131,072` | `q4_0` | **`6,713 MiB`** | **`0` (100% GPU)** | `591–997 t/s` | **`64.7–172.1 tok/s`** | — |
| `128k-turbo3` | `build-turboquant` | `131,072` | `turbo3` | **`6,333 MiB`** | **`0` (100% GPU)** | `~500+ t/s` | `58.31 tok/s` | — |
| `gpu-200k` | `build-cuda` | `204,800` | `q4_0` | `6,943 MiB` | `0` (100% GPU) | `~650 t/s` | `40.70 tok/s` | — |
| `256k-deep` | `build-cuda` | `262,144` | `q4_0` | `7,071 MiB` | `2–4` | **`715.1 t/s`** *(22.5K)* | `32.0–35.4 tok/s` | — |
| **`256k-turbo3`** | `build-turboquant` | `262,144` | `turbo3` | `6,772–7,098 MiB` | `4–6` | `222 t/s` *(22.5K)* | **`43.6–46.7 tok/s`** | **100% Exact Match** |
| **`256k-turbo3-gpu`** | `build-turboquant` | `262,144` | `turbo3` | **`6,669 MiB`** | **`0` (100% GPU)** | `376 t/s` *(22.5K)* | `29.71 tok/s` | **100% Exact Match** |
| **`256k-turbo2`** | `build-turboquant` | `262,144` | `turbo2` | `7,127 MiB` | `0–2` | `552 t/s` | **`59.71 tok/s`** | — |
| **`384k-turbo2`** | `build-turboquant` | `393,216` | `turbo2` | **`7,037 MiB`** | **`0` (100% GPU)** | **`663.5 t/s`** | **`38.70 tok/s`** | — |

### C. Why Steady `draft-mtp` (`n=2`) Beat `draft-mtp-adaptive` (`n=4`)
On open-ended prose generation at 256K `turbo3`, `draft-mtp-adaptive` (`n=4`) dropped to **`31.1%` acceptance (`27.76 tok/s`)** due to over-drafting with a 1-layer MTP head. Switching `256k-turbo3` back to steady **`ngram-mod,draft-mtp` (`n=2`)** jumped acceptance to **`91.5%` (`86 / 94`)** and **`43.6–46.7 tok/s`**. (`-AdaptiveMtp` remains available as an optional switch.)
