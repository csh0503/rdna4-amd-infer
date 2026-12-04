# <img src="docs/icons/chip.svg" width="24" height="24" align="absmiddle" alt=""/> rdna4-amd-infer (Bonsai 2.5 27B 256K Fork for RX 9070 XT)

Fork of [`SaloQT/rdna4-amd-infer`](https://github.com/SaloQT/rdna4-amd-infer) adding custom RDNA4 (`gfx1201`) `Q2_0`/Hadamard kernels, a zero-copy CJK+ASCII MTP draft head, dynamic 256K memory growth, and Windows DXGI local VRAM reservation for **PrismML Ternary Bonsai 2.5 27B** on a 16 GB AMD Radeon RX 9070 XT.

[Speed & Benchmarks](#measured-performance-rx-9070-xt-16-gb-windows-11-2026-12-0304) · [Accuracy Checks](#accuracy-and-fidelity-checks) · [Quick Start](#quick-start-windows) · [繁體中文說明](#繁體中文說明rx-9070-xt-16-gb256k-上下文優化版) · [Upstream Models](#upstream-engine-and-other-models-saloqtrdna4-amd-infer) · [Credit and License](#credit-and-license)

## What this fork adds (Ternary Bonsai 2.5 27B at 256K)

Upstream base (`90f9ca1`, with [PR #54](https://github.com/SaloQT/rdna4-amd-infer/pull/54) merged): these Bonsai 2.5 27B RDNA4 kernels, zero-copy MTP head, and 256K defaults are now merged into upstream `main` (along with the follow-up `raw_gemm_ok` prefill fix that doubled `Q2_0` prefill speed past `1,070 tok/s`). This fork keeps the updated benchmarks, documentation, and latest upstream vision/sampling fixes ready to clone:

- Custom `gfx1201` kernels in [`engine/kernels/ie_saluki_q20_bonsai.inc`](engine/kernels/ie_saluki_q20_bonsai.inc) for 2-bit ternary `Q2_0` GEMV (`t1`/`t4`/`t8`/`t16`), prefill GEMM (`rq128_q20`), and fused Hadamard-1024 RMSNorm / SwiGLU (`0` VGPR/SGPR spills).
- Zero-copy 98,304-row CJK+ASCII/code raw `Q2_0` MTP draft head (`0.39 MB` on GPU, saving `141.6 MB` VRAM over dequantizing the full 248K output matrix).
- Dynamic `at_part` scratch buffer (`16 MiB` startup, growing up to `219.5 MiB` at 256K) and vision scratch sharing with the main arena (`0 MiB` extra VRAM).
- Windows DXGI local VRAM reservation (`IDXGIAdapter3::SetVideoMemoryReservation`), raising available local VRAM budget from `8.25 GiB` to `15.06 GiB` when desktop apps like Chrome or Blender are open.
- Adaptive MTP draft stopping based on cumulative draft survival probability (`cp_min` / `g8`).

Merged upstream PR: [SaloQT/rdna4-amd-infer#54](https://github.com/SaloQT/rdna4-amd-infer/pull/54) (original submission branch kept at [`feat/bonsai25-rdna4-256k`](https://github.com/csh0503/rdna4-amd-infer/tree/feat/bonsai25-rdna4-256k)).

## Measured performance (RX 9070 XT 16 GB, Windows 11, 2026-12-03/04)

| Workload | Baseline (`IE_BONSAI_KERNELS=0`, `f16` KV, no draft) | This Fork (RDNA4 kernels, `q8` KV, MTP 7) | Notes |
|---|---:|---:|---|
| 3.2K cold prefill + decode (256K ctx, post-merge) | 188.8 tok/s prefill (4K) | **1,078.7 tok/s** prefill · **180.8 tok/s** decode | `3,276` prompt tokens in `3.04 s` (`196.5 tok/s` server, `8,435 MB` free VRAM) |
| Open WebUI live streaming (256K ctx) | 62.7 tok/s (32K) | **136.8 tok/s** median (`122.5-147.3`) | 3-pass average over math, Python, Chinese chat |
| Long-context decode (`16.5K` prompt, 256K ctx) | does not fit at 256K | **179.4 tok/s** (`5.56` tok/step) | `8.73 GiB` VRAM, `0 MiB` spill (pre-PR-merge `522.0 tok/s` prefill) |

## Accuracy and fidelity checks

All checks used `Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf` with greedy decoding (`temperature=0`, `reasoning_effort=low`, `reasoning_budget=2048`, `max_tokens=3072`).

| Benchmark | Scope | Result | Reference / Comparison |
|---|---|---:|---|
| WikiText-2 Raw PPL | 2,048 tokens (1,791 scored) / 4,096 tokens (3,583 scored) | **7.7378** (2K) / **11.1494** (4K) | `f16` KV baseline: `7.8051` (2K) / `11.2650` (4K) |
| Logit KLD vs upstream `q8` KV | 1,791 positions | mean **0.000228**, **99.55%** same top-1 | isolates custom RDNA4 kernel error |
| Logit KLD vs upstream `f16` KV | 1,791 positions | mean **0.000493**, **99.33%** same top-1 | end-to-end difference including `q8` KV |
| OpenAI HumanEval | Full 164 / 164 tasks | **161 / 164 (98.17%)**, `157.1 tok/s` med | `2` truncated at 3,072 tokens |
| OpenAI GSM8K (subset) | First 100 consecutive test problems (`test[0:100]`) | **96 / 100 (96.0%)**, `133.6 tok/s` med | `95%` Wilson CI: `90.2%-98.4%`, `0` truncated |
| GSM8K 20-problem A/B (`test[0:20]`) | Baseline vs Optimized (identical prompt) | **19/20** vs **18/20** (`19/20` exact match) | `63.7 -> 135.0 tok/s` (`2.12x` tok/s, `2.33x` wall) |

## Trade-offs and known limits

- Target GPU: custom kernels target RDNA4 (`gfx1201`, RX 9070 / RX 9070 XT). Other architectures fall back to generic HIP kernels.
- Draft head coverage: the zero-copy draft head covers the 98,304 most frequent CJK + ASCII/code rows instead of the full 248K vocabulary. Rare tokens outside that table are still sampled accurately by the target verifier, just not drafted.
- Context vs KV precision: 256K relies on `q8` KV quantization rather than `f16`. In the 1,791-position WikiText-2 check above, switching `f16 -> q8` KV caused a `0.000360` mean KL divergence and lowered perplexity slightly (`7.8051 -> 7.7641`).
- Windows stability: do not enable `IE_MTP_Q8=1` (evicts VRAM at 256K) or `IE_FLUSH_EVERY=128` (stalls on Windows ROCm NULL stream).

## Quick start (Windows)

Needs Git Bash, MinGW `gcc`/`g++`, Python 3.12, and user-space ROCm wheels in a venv named `.rocm-venv` at the repo root (`python -m venv .rocm-venv`, then install with that venv's `pip`):

```bash
pip install rocm-sdk-core rocm-sdk-libraries rocm-sdk-device-gfx1201
```

On a PC with an integrated GPU, `scripts/env-rocm.ps1` selects the `gfx1201` device; set `IE_HIP_DEVICE=N` to pick a GPU by hand.

Put [`Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf`](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) (and optional `Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf` for vision, or `Ternary-Bonsai-2.5-27B-Q2_0.gguf`) in `models/`, then build and start the OpenAI-compatible server at `http://127.0.0.1:8090/v1`:

```powershell
cd engine && sh build-win.sh
powershell -File serve-bonsai.ps1
```

`serve-bonsai.ps1` defaults to 256K context (`-Ctx 262144`), dynamic 2 MiB VMM `q8` KV, 7-step MTP drafting (`-Draft 7 -DraftPmin 0.42`), `-Effort medium`, `-DryMultiplier 0`, and GPU vision when `mmproj` is present. Full details: [`engine/SERVE.md`](engine/SERVE.md#ternary-bonsai-25-27b-q2_0). Linux users can build with `cd engine && make` and launch `./build/ie-serve ../models/MODEL.gguf --backend gpu --hsaco build/ie_kernels.hsaco --port 8090`.

## 繁體中文說明（RX 9070 XT 16 GB／256K 上下文優化版）

本分支已同步合入 [`SaloQT/rdna4-amd-infer`](https://github.com/SaloQT/rdna4-amd-infer) 最新主線（`90f9ca1`，含已合併的 [PR #54](https://github.com/SaloQT/rdna4-amd-infer/pull/54) 與後續首字預填修正與多項看圖快取修復），專門針對 AMD Radeon RX 9070 XT（16 GB、Windows 11）運行 PrismML Ternary Bonsai 2.5 27B：在 256K 長上下文與圖片輸入同時啟用下，最新實測 3.2K 冷啟動預填達 **1,078.7 tok/s**、生成達 **180.8 tok/s**（Open WebUI 串流中位數 **136.8 tok/s**），且不溢位到系統記憶體。

主要改動包含 8 支零溢位 RDNA4 專用計算核心、免複製的 98,304 詞草稿表（保留完整常用繁簡中文、英文與程式碼，省下 141.6 MB 顯存）、動態 256K 緩衝配置，以及 Windows DXGI 顯存保留（開啟 Chrome 或 Blender 時仍維持 15.06 GiB 可用配額）。

公開基準實測（溫度 0、精簡思考模式）：WikiText-2 與原版 8-bit KV 首選詞一致率 99.55%（平均 KL 誤差 0.000228）；OpenAI HumanEval 全套 164 題通過 161 題（98.17%，中位數 157.1 tok/s）；GSM8K 測試集前 100 題答對 96 題（96.0%，中位數 133.6 tok/s）；前 20 題與原版未加速（32K、FP16 KV）對照，答案 19/20 一致，生成速度從 63.7 提升至 135.0 tok/s（2.12 倍）。

Windows 免安裝完整 ROCm，編譯後執行 `powershell -File engine\serve-bonsai.ps1` 即可於 `http://127.0.0.1:8090/v1` 啟動預設配置（256K 上下文、q8 KV、7 步草稿預測與圖片理解）。請勿手動開啟 `IE_MTP_Q8=1`（256K 會溢位）或 `IE_FLUSH_EVERY=128`（Windows ROCm 會卡住）。

---

## Upstream engine and other models (`SaloQT/rdna4-amd-infer`)

The underlying C11 engine, formally verified core (`hanw/amd.c`), Windows WDDM port, and kernels for **Inkling-2-Mini 26B (`IQ3_XXS`)** and **Saluki-27B (`Qwen3.8 IQ2-mix`)** come from upstream [`SaloQT/rdna4-amd-infer`](https://github.com/SaloQT/rdna4-amd-infer). Those upstream sections and benchmarks are kept below for reference.

<details>
<summary><b>Upstream Inkling-2-Mini (221 tok/s @ 96K) & Saluki-27B (163 tok/s @ 128K) overview & scoreboard</b></summary>

<p align="center">
  <a href="https://saloqt.github.io/rdna4-amd-infer/">
    <img src="docs/hero-scoreboard.svg" alt="RX 9070 XT 16GB Matched Live Benchmarks: Inkling-2-Mini 26B IQ3_XXS 221.3 tok/s snake decode and 5,396 tok/s 24.1K OMP prefill; Saluki-27B Qwen3.8 IQ2-mix 162.9 tok/s snake decode and 1,349 tok/s 19.8K OMP prefill" width="100%"/>
  </a>
</p>

- **Fast decode and prefill:** Inkling-2-Mini `IQ3_XXS` 221.3 tok/s decode and 5,396 tok/s prefill on a 24.1K-token prompt; Saluki-27B `IQ2-mix` 162.9 tok/s and 1,349 tok/s on 19.8K.
- **4.5-6.7x faster than stock llama.cpp** on Inkling-2-Mini `IQ3_XXS`: 102 vs 23 tok/s plain decode, 221 vs 33 tok/s with DSpark, 5,396 vs 983 tok/s cold prefill.
- **Long context in 16 GB VRAM:** up to 256K filled context with DSpark speculative decoding on Inkling-2-Mini (107.5 tok/s live at 261K tokens); 128K on Saluki-27B.
- **Image input with zero extra VRAM:** RDNA4 WMMA vision encodes an image in 29-76 ms.
- **Drop-in server:** `ie-serve` speaks the OpenAI API (`/v1/chat/completions`, streaming, tool calls) and works with Open WebUI, OpenCode, OMP, Cline and the OpenAI SDKs.
- **Live demo (Inkling-2-Mini):** [1080p 30 fps MP4 (8.6 MB)](https://github.com/SaloQT/rdna4-amd-infer/releases/download/media-demo/inkling2-live-demo-1080p.mp4)

</details>

<details>
<summary><b>Upstream Fast Defaults & Quick Start for Inkling-2-Mini / Saluki-27B / Linux</b></summary>

### Inkling-2-Mini 26B (`IQ3_XXS`)

- **96K (default, fastest everyday setup):** all 24 physical layers stay in VRAM (~3.7-3.9 GB free; ~221-320 tok/s decode, ~5,400-6,100 tok/s cold prefill): `powershell -File engine\serve-inkling2.ps1`
- **128K (low-VRAM long context):** `powershell -File engine\serve-inkling2.ps1 -Ctx 131072 -GlobKv q4rot -DsGlobWin 8192 -MoeCacheSlots auto`
- **256K (max context in 16 GB):** `powershell -File engine\serve-inkling2.ps1 -Ctx 262144` (~107-156 tok/s decode with `Q4_K` output weight + `Q4_K` DSpark)

> Keep `output.weight` and DSpark at `Q4_K` (`scripts/inkling2_requant.py` and `scripts/inkling2_dspark_convert.py`); using `Q8_0` skips the 2-tier shortlist, zero-sync split head, and fused DSpark layer kernels.

### Saluki-27B (`Qwen3.8 IQ2-mix`)

- **Saluki-27B 128K (default):** `q8` KV (4.85 GB at 128K), `--draft 7` (`pmin 0.4`), `IE_MTP_EMBED=1`: `powershell -File engine\serve-saluki.ps1`

### Linux build notes

`ie-serve` links libpng and libjpeg for image input (`libpng-dev` + `libjpeg-dev` on Debian/Ubuntu, `libpng` + `libjpeg-turbo` on Arch). See [`docs/technical-notes.md`](docs/technical-notes.md) and [`engine/SERVE.md`](engine/SERVE.md).

</details>

<details>
<summary><b>Upstream Inkling-2-Mini & Saluki-27B Benchmark Tables (R00-R89)</b></summary>

All numbers are true host wall clock on one RX 9070 XT 16 GB (Windows 11 WDDM) from upstream `SaloQT/rdna4-amd-infer`:
- [Interactive dashboard](https://saloqt.github.io/rdna4-amd-infer/)
- [89-round progress chart](docs/progress-chart.svg)
- [Inkling-2-Mini vs llama.cpp comparison JSON](docs/llamacpp-comparison.json)
- [Saluki-27B chart](docs/saluki-benchmarks.svg) and [ledger](docs/saluki-ledger.json)
- [Kernel masks and rollback switches](docs/kernel-controls.md)
- [Research summary](docs/research-summary.md) and [round ledger](docs/40round-ledger.json)

| Setup (Inkling-2-Mini `IQ3_XXS`, 24-26K OMP prompt) | Plain decode | With DSpark | Cold prefill |
|---|---:|---:|---:|
| `amd-infer` (upstream `main`) | **102.1 tok/s** | **221.3 tok/s** (5 drafts) | **5,396 tok/s** (4.5 s) |
| llama.cpp `b12847` Vulkan | 22.7 tok/s | 33.1 tok/s (3 drafts), 32.4 (5 drafts) | 983 tok/s (26.2 s) |
| llama.cpp `b12847` ROCm (HIP) | 23.1 tok/s | - | 402 tok/s (63.8 s) |

</details>

## Repository structure

| Path | Contents |
|---|---|
| [`engine/src/`](engine/src) | C11 engine: GGUF v3, HIP loader, arena planner, DSpark/MTP, disk cache, HTTP server, vision |
| [`engine/kernels/`](engine/kernels) | Custom `gfx1201` kernels (including [`ie_saluki_q20_bonsai.inc`](engine/kernels/ie_saluki_q20_bonsai.inc) for Bonsai 2.5 27B) |
| [`engine/core/`](engine/core) & [`engine/laws/`](engine/laws) | Formally verified indexing/quantization core from [`hanw/amd.c`](https://github.com/hanw/amd.c) |
| [`engine/tools/`](engine/tools) & [`engine/tests/`](engine/tests) | Build scripts, `objdump` spill checks, CPU, DRY, shortlist, vision and cache tests |
| [`engine/serve-bonsai.ps1`](engine/serve-bonsai.ps1) · [`engine/serve-inkling2.ps1`](engine/serve-inkling2.ps1) · [`engine/serve-saluki.ps1`](engine/serve-saluki.ps1) | Server launchers with tuned defaults |
| [`data/inkling2-shortlist/`](data/inkling2-shortlist) | Portable DSpark vocabulary shortlists |
| [`scripts/`](scripts) | Requantizer, shortlist builder, benchmark harness, dashboard and chart generators |
| [`docs/`](docs) | GitHub Pages dashboard, round ledger, charts, research notes |

## FAQ

<details>
<summary><b>Do I need a system ROCm install on Windows?</b></summary>

No. `engine/build-win.sh` compiles the `gfx1201` kernels with user-space `rocm-sdk` Python wheels (`amdclang`, `ld.lld`, `hipblas.dll`) on top of the standard Adrenalin driver.
</details>

<details>
<summary><b>How do 26B-27B models and 256K context fit in 16 GB?</b></summary>

For Ternary Bonsai 2.5 27B, 256K fits in 16 GB via `Q2_0` ternary weights, dynamic 2 MiB VMM `q8` KV growth, a zero-copy 98,304-row `Q2_0` draft head (`0.39 MB`), arena-shared vision scratch, and Windows DXGI VRAM reservation (`15.06 GiB` local budget). For Inkling-2-Mini 256K, `-Ctx 262144` stores the 8 global KV layers as `Q4_0` with a Hadamard rotation, rings DSpark's KV, and keeps outer MoE layers in host RAM behind a VRAM expert cache.
</details>

<details>
<summary><b>Does it work with Open WebUI, OpenCode, OMP, Cline or the OpenAI SDK?</b></summary>

Yes. `ie-serve` exposes `/v1/chat/completions` and `/v1/models` with streaming, reasoning effort (`--effort`), tool calling, image input and a loop penalty (DRY) that pauses inside tool calls.
</details>

<details>
<summary><b>Which GPUs are supported?</b></summary>

The custom kernels target the RDNA4 `gfx1201` (Radeon RX 9070 XT / RX 9070) with native `wave32` and WMMA. The base HIP kernels can be built for other `amdgcn` targets with `GPU_ARCH=...` in `engine/Makefile`.
</details>

## Credit and license

The base C11 runtime, formally verified core (`engine/core/ie_core.h`), base `gfx1201` kernels, Inkling-2-Mini / Saluki-27B optimizations, and `ie-serve` architecture come from Han Wang's [`hanw/amd.c`](https://github.com/hanw/amd.c) and [`SaloQT/rdna4-amd-infer`](https://github.com/SaloQT/rdna4-amd-infer), and `engine/src/iq3s_grid.h` carries ggml's MIT header. Upstream has no `LICENSE` file, so this repository does not apply a separate open-source license over that code. If upstream adds a license or asks for changes or removal, this repo will follow.

<sub>Built on Windows 11 with an AMD Radeon RX 9070 XT (`gfx1201`) on top of [`SaloQT/rdna4-amd-infer`](https://github.com/SaloQT/rdna4-amd-infer) and [`hanw/amd.c`](https://github.com/hanw/amd.c).</sub>
