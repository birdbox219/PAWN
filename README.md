# ♟️ PAWN — Low-VRAM Agentic Workflow & Smart Model Router

> **Let fast local *Pawns* handle the repetitive work on your 8 GB GPU — save expensive frontier cloud models for the complex thinking.**

**PAWN** is an open-source local-first AI agent workflow and routing architecture designed for everyday **8 GB VRAM consumer GPUs**. Modern coding and automation agents burn massive amounts of frontier API tokens on mechanical, repetitive steps — reformatting files, applying small diffs, summarizing logs, boilerplate edits, and tool glue.

**PAWN's goal is simple:** drop transparently in front of **any existing agentic harness** (OpenCode, Cline, Roo Code, Claude Code, Cursor, Continue, Open WebUI, etc.) without disrupting your normal workflow — automatically routing lightweight/repetitive tasks to an ultra-fast **local 8 GB VRAM engine (`0` API tokens)** and reserving frontier models strictly for hard reasoning and complex architecture.

---

## 🧩 System Architecture (Full Vision)

```mermaid
flowchart LR
    H["Any Agentic Harness<br/>(OpenCode, Cline, Roo Code, Cursor, Continue, Open WebUI)"]
    R["♟️ PAWN Smart Router Proxy<br/>(Phase 2 — Planned)<br/>Lightweight router models (e.g. JAV) + configurable rules"]
    L["⚡ PAWN Local Engine (Phase 1 — LIVE NOW)<br/>Patched CUDA + TurboQuant llama.cpp<br/>8 GB VRAM | 65–172 tok/s | 128K–384K ctx | $0/token"]
    F["👑 Frontier Cloud Models<br/>(Claude / GPT / Gemini)<br/>Complex architecture & deep reasoning only"]

    H -->|"Standard OpenAI API (zero workflow disruption)"| R
    R -->|"Small edits, diffs, boilerplate, summaries, tool glue"| L
    R -->|"Hard reasoning, multi-file architecture, escalation"| F
    L -->|"Auto-escalate on low confidence / retry"| F
```

---

## 🗺️ Project Roadmap

PAWN is being built layer-by-layer so every milestone is immediately usable on its own:

- ### ✅ Phase 1 — PAWN Local Low-VRAM Inference Engine *(Released & Live Now!)*
  Before a local router can take real agentic load off frontier models, **an 8 GB GPU has to actually handle long agent contexts (64K–384K) fast and without crashing into Windows WDDM spillover**. Phase 1 solves this completely:
  - Custom **13-line `fattn.cu` low-VRAM patch** (`GGML_CUDA_FA_NO_F16_DEQUANT=1`) saving **~911 MiB VRAM at 256K**
  - **Dual-engine CUDA architecture:** Mainline CUDA (`64K–128K`, DFlash, Sparse MoE) + TurboQuant CUDA (`256K–384K` `turbo3`/`turbo2` KV)
  - **Default `ngram-mod` speculative stacking** (`0.0 MiB` extra VRAM → verified **`172.08 tok/s`** on code edits!)
  - **Live Auto-WDDM-Guard** with surgical FFN-only CPU offloading + dynamic `--cpu-moe` / `--moe-cache-mib` for 35B Sparse MoEs
  - Model-agnostic universal launcher ([`start-llm.ps1`](start-llm.ps1)) with pure-.NET `<10 ms` GGUF auto-inspection & drag-and-drop presets

- ### 🚧 Phase 2 — PAWN Smart Router Proxy *(Planned — Next Milestone)*
  A transparent, drop-in OpenAI-compatible proxy layer sitting between your agent harness and both your local PAWN engine and frontier APIs:
  - **Task-complexity routing** powered by lightweight routing/classifier models (such as **JAV / Javelin**-class routers and small specialized classifiers) combined with user-configurable rules
  - **Requirement-aware routing signals:** prompt/context size, tool-call complexity, edit vs. planning intent, file count, and latency/cost budgets
  - **Zero-disruption drop-in:** point any harness's base URL to PAWN once and keep using your tools normally

- ### 📋 Phase 3 — Agentic Harness Ecosystem & Efficiency Telemetry *(Planned)*
  - **Automatic escalation fallback:** if a local Pawn model hits low confidence, tool-schema errors, or repeated retries, seamlessly escalate the turn to the frontier model
  - **Token & cost savings telemetry:** live local-vs-frontier offload ratio, tokens saved, and estimated API cost reduction
  - **One-click harness presets** for OpenCode, Cline, Roo Code, Continue, and Open WebUI

---

## 🏆 Phase 1 Headline Benchmarks (RTX 4060 Laptop 8 GB, Windows 11)

*Measured live on a real **8 GB RTX 4060 Laptop** running a 9B hybrid model (`Q4_K_M`, 5.48 GiB) while Windows DWM, browser, IDE, and NVIDIA Overlay hold ~800–1,050 MiB VRAM (~7.0 GB usable):*

| Workload (8 GB VRAM, Windows 11) | Stock / GUI Default | **PAWN Engine (Phase 1)** | Gain |
|---|---:|---:|---|
| **128K Context Code Edits** | `12–18 tok/s` *(WDDM spill!)* | **`172.08 tok/s`** (`6,713 MiB`, 100% GPU) | **~10× faster** (2.42× over MTP alone) |
| **128K Standard Generation** | `18–25 tok/s` *(or OOM)* | **`64.7–71.2 tok/s`** (100% GPU) | **~3× faster, 0 spill** |
| **TRUE 256K Context (`262,144`)** | OOM / `~10–20 tok/s` | **`43.6–59.7 tok/s`** (**100% NIAH @ 22.5K!**) | **−911 MiB prefill scratch** + TurboQuant |
| **EXTREME 384K Context (`393,216`)** | Impossible in 8 GB | **`38.70 tok/s` (100% GPU, `7,037 MiB`)** | **Fits 393K tokens 100% in 8 GB!** |
| **35B Sparse MoE (`Qwen3.6-35B-A3B`)** | Slow / naive CPU offload | **`12–26 tok/s`** w/ `128K–256K q8_0 KV` | Dynamic `--cpu-moe` + `--moe-cache-mib` |

---

## ⚔️ Why PAWN Engine vs. LM Studio on 8 GB VRAM (Honest Comparison)

LM Studio is a great desktop GUI for beginners, but **8 GB VRAM on Windows 11 is a razor-thin cliff**: crossing even `100 MiB` over free VRAM triggers **Windows WDDM Shared GPU Memory spillover** over PCIe, collapsing generation from `~65 tok/s` down to `12–17 tok/s` — making local models unusable inside real agent loops.

| Feature / Bottleneck | **LM Studio** | **PAWN Engine (Phase 1)** | Impact on 8 GB Agent Workflows |
|---|---|---|---|
| **UI / App VRAM Overhead** | **150–400 MiB GPU VRAM** + 400–800 MB RAM (Electron UI) | **0 MiB GPU VRAM** (~50 MB RAM, headless server) | On a 7.0 GB usable budget, Electron alone often pushes a 128K context into WDDM spill. |
| **256K FlashAttention Scratch (`fattn.cu`)** | Stock `llama.cpp` allocates **~1,024 MiB F16 K/V dequant scratch** at 256K | **Custom `GGML_CUDA_FA_NO_F16_DEQUANT=1` patch** routes to native quantized vec FA (**~193 MiB**, **−911 MiB saved!**) | Unlocks true **256K–384K** agent contexts on 8 GB VRAM without OOM. |
| **MTP / Speculative Draft KV Quantization** | Draft KV defaults to **uncompressed F16** (`+512 MiB` @ 128K, `+1,024 MiB` @ 256K) | Explicitly sets **`-ctkd` / `-ctvd`** matching target KV + `--spec-draft-n-ubatch 64` | Eliminates a hidden 368–736 MiB VRAM leak that silently throttles Windows GPUs. |
| **`ngram-mod` Speculative Stacking** | Not exposed in UI | **Enabled by default:** `--spec-type ngram-mod,draft-mtp` (or `draft-dflash` / `ngram-mod`) at **0.0 MiB extra VRAM** | Verified **`71.24 → 172.08 tok/s` (2.42×)** on code edits & **119.3 tok/s** even on non-MTP models! |
| **TurboQuant 2-bit / 3-bit KV (`turbo3`/`turbo2`)** | Not available (`q4_0` / `q8_0` only) | **Dual-Engine Routing:** Mainline CUDA (64K–128K, MoE) + **TurboQuant CUDA** (256K–384K) | `turbo3` hits **100% 22.5K Needle-in-a-Haystack** in **−392 MiB less VRAM** than `q4_0`; `turbo2` fits **384K 100% on GPU**. |
| **Windows WDDM Spillover Protection** | Static `-ngl` slider (no live VRAM check; spills silently into Shared RAM) | **Live Auto-WDDM-Guard:** Reads `nvidia-smi` free VRAM at launch, keeps `275 MiB` cushion | Zero silent 100× PCIe slowdowns even when browser, IDE, and overlays are open. |
| **Partial Offload Strategy** | Coarse **whole-layer `-ngl`** (moves slow Attention + SSM/DeltaNet layers to CPU) | **Surgical FFN-Only Offload** (`-ot blk.(0\|1\|...).ffn_.*=CPU --load-mode none` + SIMD weight repacking) | Keeps **100% of Attention & Gated-DeltaNet SSMs on GPU**, minimizing CPU offload penalty. |
| **DFlash & Sparse MoE Expert Cache** | Limited / lagging upstream flags | Native **`-DraftModel` auto-DFlash** (`2.2×–3.2×`) + **`--cpu-moe` + dynamic `--moe-cache-mib`** | Runs 35B Sparse MoEs (`Qwen3.6-35B-A3B`) across 8 GB VRAM + 32 GB RAM at `12–26 tok/s`. |
| **Vision Projector (`mmproj`)** | Typically consumes 800–1,200 MiB GPU VRAM | **`-Vision` / `-Mmproj` uses `--no-mmproj-offload`** (**0 MiB GPU VRAM**) | Preserves full 128K–256K context budget while supporting multimodal inputs. |

> **When is LM Studio still a good fit?** If you want a visual desktop chat app, one-click model search/downloads, and only run small contexts (`8K–32K`), LM Studio is super convenient. **Use PAWN** when you want an **8 GB GPU to act as a high-speed, long-context agent backend (`64K–384K`, up to `172 tok/s`)** — and as the foundation for the upcoming **PAWN Smart Router Proxy**.

---

## 🚀 Quick Start — Phase 1 Engine (Windows 10/11)

### Option 1: Prebuilt Binaries — RTX 40-Series (`sm_89`, e.g. RTX 4060 / 4070)
> **Compatibility note:** The `v1.0.0` prebuilt release zips target **RTX 40-series Ada Lovelace (`sm_89`) + AVX-VNNI CPUs** (Intel 12th–14th gen, AMD Ryzen 7000/8000/9000). On an **RTX 20 / 30 / 50** GPU or older CPU? Run the 1-click builder in [Option 2](#option-2-build-for-any-nvidia-gpu-rtx-20--30--40--50-series).

1. **Clone this repository**, then download the release zips from **[GitHub Releases](https://github.com/birdbox219/PAWN/releases)**:
   - `pawn-engine-cuda-win-x64-rtx40-sm89.zip` *(required for 64K–128K, DFlash, and MoE profiles)*
   - `pawn-engine-turboquant-win-x64-rtx40-sm89.zip` *(required for 256K `turbo3` and 384K `turbo2` profiles)*
   - `cudart-win-cuda13.0-x64.zip` *(only needed if you do **not** have NVIDIA CUDA Toolkit 13.0 installed — extract the 3 DLLs into `build-cuda\bin\` and `build-turboquant\bin\`)*
2. **Extract both engine zips** into the `PAWN` folder:
   ```text
   PAWN/
   ├── start-llm.ps1
   ├── presets/
   ├── build-cuda/bin/llama-server.exe
   ├── build-turboquant/bin/llama-server.exe
   └── models/
       └── your-model.gguf    <-- Drop any .gguf model(s) here!
   ```
3. **Launch the PAWN Engine** (PowerShell, or double-click / drag-and-drop any `.gguf` onto a `.bat` inside `presets/`):
   ```powershell
   # Auto-loads the first .gguf in models\ at 128K context + ngram-mod stacking:
   .\start-llm.ps1 -Profile fast-128k

   # Pass any model filename, unique substring, or full path:
   .\start-llm.ps1 -Model OmniCoder-9B-Q4_K_M.gguf -Profile fast-128k -NoReasoningPreserve

   # Pair a 9B model with a DFlash drafter (ngram-mod + draft-dflash stacked):
   .\start-llm.ps1 -Model Qwen3.5-9B-Heretic.gguf -DraftModel Qwen3.5-9B-DFlash-Q4_K_M.gguf -Profile agent-64k

   # Run a 35B Sparse MoE across 8 GB VRAM + 32 GB RAM (128K q8_0 KV):
   .\start-llm.ps1 -Model Qwen3.6-35B-A3B-UD-IQ4_XS.gguf -Profile moe-128k

   # TRUE 256K context with TurboQuant 3-bit KV (100% 22.5K NIAH verified):
   .\start-llm.ps1 -Model your-model.gguf -Profile 256k-turbo3

   # Preview the exact command & live VRAM calculation without starting:
   .\start-llm.ps1 -Profile fast-128k -DryRun
   ```
4. **Connect your Agentic Harness (OpenCode / Cline / Roo Code / Continue / Open WebUI):**
   - **Base URL:** `http://127.0.0.1:8080/v1`
   - **API Key:** `pawn-local` *(any non-empty string)*
   - **Model ID:** printed in the startup banner (or set `-Alias my-pawn`).

---

### Option 2: Build for Any NVIDIA GPU (RTX 20 / 30 / 40 / 50 Series)
Prerequisites: Visual Studio 2022 (`Desktop development with C++`), NVIDIA CUDA Toolkit (12.x or 13.x), `cmake`, `ninja`, `git`.

```powershell
# Auto-detect your exact GPU & CPU for peak local speed:
.\scripts\build.ps1

# Or target a specific GPU / portable release build:
.\scripts\build.ps1 -CudaArch "86-real"                   # RTX 3060 / 3060 Ti / 3070 (Ampere)
.\scripts\build.ps1 -CudaArch "75-real"                   # RTX 2060 / 2070 / 2080 (Turing)
.\scripts\build.ps1 -CudaArch "120-real"                  # RTX 5060 / 5070 (Blackwell)
.\scripts\build.ps1 -CudaArch "75;86;89;120" -PortableCpu # Universal multi-GPU AVX2 build
```

---

## 📋 Profile Reference (`-Profile`)

| Profile | Engine | Context | KV Quant | Speculative Stack | Best Use Case |
|---|---|---:|---|---|---|
| **`agent-64k`** | `build-cuda` | `65,536` | `q4_0` | `ngram-mod` (+ MTP/Draft) | Fast multi-turn coding agents (`--no-reasoning-preserve` ON, ~1 GiB VRAM headroom) |
| **`turbo-64k`** | `build-cuda` | `65,536` | `q8_0` | `ngram-mod` (+ MTP/Draft) | Near-lossless KV accuracy at 64K (100% GPU) |
| **`fast-128k`** *(default)* | `build-cuda` | `131,072` | `q4_0` | `ngram-mod` (+ MTP/Draft) | Best daily driver: **65 tok/s** normal, **172 tok/s** code edits (100% GPU) |
| **`gpu-200k`** | `build-cuda` | `204,800` | `q4_0` | `ngram-mod` | Maximum 100%-GPU `q4_0` context without TurboQuant |
| **`256k-deep`** | `build-cuda` | `262,144` | `q4_0` | `ngram-mod` | Fastest long-prompt prefill at 256K (`475–715 t/s` @ 22.5K prompt) |
| **`128k-turbo3`** | `build-turboquant` | `131,072` | `turbo3` | `ngram-mod` (+ MTP) | Ultra-low VRAM 128K (`−392 MiB` smaller than `q4_0`, 100% GPU) |
| **`256k-turbo3`** / **`256k-mtp`** | `build-turboquant` | `262,144` | `turbo3` | `ngram-mod` (+ MTP) | Best TRUE 256K balance (**44–47 tok/s**, **100% 22.5K NIAH**) |
| **`256k-turbo3-gpu`** | `build-turboquant` | `262,144` | `turbo3` | `ngram-mod` | TRUE 256K **100% on GPU** (0 FFN offload, **100% 22.5K NIAH**) |
| **`256k-turbo2`** | `build-turboquant` | `262,144` | `turbo2` | `ngram-mod` (+ MTP) | Maximum 256K decode speed (**~60 tok/s**) |
| **`384k-turbo2`** | `build-turboquant` | `393,216` | `turbo2` | `ngram-mod` | Extreme 384K context **100% on GPU** (`38.7 tok/s`, `664 t/s` prefill) |
| **`ultra-512k`** | `build-cuda` | `524,288` | `q4_0` (RAM) | `ngram-mod` (+ MTP) | 512K RAM-KV (`-nkvo`) with all weights on GPU |
| **`moe-128k`** | `build-cuda` | `131,072` | `q8_0` | `ngram-mod` | 24B–35B Sparse MoE (`--cpu-moe` + dynamic `--moe-cache-mib`, 16–32 GB RAM) |
| **`moe-256k`** | `build-cuda` | `262,144` | `q4_0` | `ngram-mod` | 24B–35B Sparse MoE at TRUE 256K context |

---

## 🔬 Inside the 13-Line Low-VRAM `fattn.cu` Patch

In stock `llama.cpp` (`ggml/src/ggml-cuda/fattn.cu`), prefill batches (`Q->ne[1] > 2`) on Turing/Ampere/Ada/Blackwell GPUs route to `MMA_F16`, forcing `need_f16_K = true` and `need_f16_V = true`. At **256K context**, CUDA allocates **~1,024 MiB of F16 scratch VRAM** purely to dequantize your quantized KV cache!

Our opt-in patch ([`patches/llama-cpp-fa-no-f16-dequant.patch`](patches/llama-cpp-fa-no-f16-dequant.patch) & [`patches/turboquant-fa-no-f16-dequant.patch`](patches/turboquant-fa-no-f16-dequant.patch)) checks `GGML_CUDA_FA_NO_F16_DEQUANT=1` and routes directly to the compiled native quantized vector FlashAttention kernel (`BEST_FATTN_KERNEL_VEC`), cutting 256K compute scratch from **`1,104 MiB` → `193 MiB`** (**−911 MiB saved!**) with zero behavior change when unset.

---

## 🧠 Recommended Local "Pawn" Models for 8 GB VRAM (+ 16–32 GB RAM)

| Role in PAWN Workflow | Model (GGUF) | Quant / Size | Profile | Expected Speed (RTX 4060 8 GB) | Strengths |
|---|---|---|---|---|---|
| **Heavy Local Worker (32 GB RAM)** | `Qwen3.6-35B-A3B` | `UD-IQ4_XS` (~17.7 GB) | `moe-128k` / `moe-256k` | **`12–26 tok/s`** | **73.4% SWE-bench Verified**, **86.0% GPQA-D**, tiny **20 KB/tok KV** |
| **Fast Diff & Edit Pawn (100% GPU)** | `Tesslate/OmniCoder-9B` | `Q4_K_M` (~5.4 GB) | `fast-128k` / `agent-64k` | **`65–172 tok/s`** | Trained specifically for minimal agentic diffs (**23.6% Terminal-Bench 2.0**) |
| **Ultra-Fast Speculative Pawn (100% GPU)** | `Qwen3.5-9B` + `Qwen3.5-9B-DFlash` | `Q4_K_M` (~5.2 GB + <1 GB) | `agent-64k -DraftModel ...` | **`75–170+ tok/s`** | Lossless **2.2×–3.2×** block diffusion + `ngram-mod` stacking |
| **Strict Format / Summary Pawn (100% GPU)** | `Gemma 4 E4B` / `Gemma 4 12B` | `Q4_K_M` (~5.0–6.6 GB) | `fast-128k` / `agent-64k` | **`50–90+ tok/s`** | Lowest hallucination & **96.7–97.2% IFEval** compliance |

---

## 💡 Windows 11 Tips
1. **Use LF (`\n`) line endings in your coding agent/editor:** `ngram-mod` matches exact token hashes; CRLF (`\r\n`) mismatches can lower n-gram hit rates on Windows.
2. **Prefer `q8_0` over `f8_e4m3` KV on Ada (`sm_89`):** 8–10× lower perplexity drift at virtually identical VRAM and speed.
3. **Skip `--cache-reuse` on hybrid SSM models (Qwen3.5 / Qwen3.6):** Gated-DeltaNet recurrent states do not support KV shifting.
4. **Full benchmark data & methodology:** See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

---

## 🙏 Credits & License
Released under the **MIT License** — see [`LICENSE`](LICENSE). Built on top of:
- [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)
- [AtomicBot-ai/atomic-llama-cpp-turboquant](https://github.com/AtomicBot-ai/atomic-llama-cpp-turboquant)
