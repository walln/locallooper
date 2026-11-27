# locallooper

Minimal Rust + Metal inference engine for [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`AD-IQ2_M`) tuned specifically for Apple M1 Max (Apple7 GPU, 32 GiB unified memory, 400 GB/s bus), with native Metal [DFlash 2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) + PLD speculative decoding and native Metal multimodal vision (`mmproj`).

## Highlights

- **Zero-copy mmap weights & AF4G64 drafter sidecar**: Maps `Inkling-2-Mini-AD-IQ2_M.gguf` (8.07 GiB) and `mmproj-Inkling-2-Mini-Q8_0.gguf` (0.32 GiB) directly into Metal shared buffers, and caches a 4-bit `AF4G64` sidecar (`210.7 MiB`, vs `397 MiB` Q8_0) for `incoai/Inkling-2-Mini-DFlash2` (`dflash2_af4_g64.bin`).
- **Hand-written Apple7 Metal kernels**: Fused 8-in-1 Q8_0 attention projections, register-tuned 4-tier verify GEMMs (`m=2`, `m=3..4`, `m=5..8`, `m=9..16`), fused `MessageGate` + RMSNorm epilogue, explicit-scalar `m<=16` router weight reuse, threadgroup-LUT MoE (`IQ2_XXS + SiTU`, `Q2_0`, `IQ4_NL`), 18-core parallel block residual mixing, split-KV FlashDecode, visit-47 prefill compaction, and long-prompt DFlash 2 2048-token SWA skip.
- **Native Metal multimodal vision (`--mmproj`)**: Full 23-layer Inkling-2 ViT (`20×20` patch conv, bilinear position embedding resize, 2D RoPE, LayerScale, bidirectional FlashAttention, `2×2` patch-merge MLP projector) paired with a zero-crate macOS ImageIO decoder (PNG, JPEG, WebP, HEIC, GIF, BMP, TIFF). Vision tokens bypass `token_embd_norm`, work with DFlash 2 tree verification, and participate in paged prefix + image caching.
- **Unified DFlash 2 + Suffix-Automaton PLD Tree Verifier**: Native 5-layer Metal DFlash 2 block-diffusion drafter (`5.91 ms` for `k=5`, `6.19 ms` for `k=7`) using `AF4G64` weights and 18.1% draft `lm_head` vocabulary subsetting (`2.27 / 2.47 ms` vs `2.76 / 3.01 ms` full). Merges DFlash 2 candidate trees and O(1) suffix-automaton Prompt Lookup Decoding (PLD) continuations into a single up-to-16-row verification batch with ancestor-bitmask attention/short-conv, online logistic acceptance calibration (`VerifyBudget`), online latency budgeting (`StepCosts`), and lossless stochastic speculative decoding (`temperature > 0`). Falls back automatically to DSpark if DFlash 2 weights are absent.
- **Paged 32-token TurboQuant KV & CoW block prefix cache**: Allocates the 8 global KV slots (`K=Q8_0`, `V=Turbo3`) in elastic 32-token GPU pages while keeping the 40 sliding-window slots in FP16 (`183.2 MiB` startup KV at default `max_ctx=65536`, `100.0%` teacher-forced oracle top-1 parity). Prefix checkpoints share immutable global pages via zero-copy refcounting with copy-on-write mid-page tails, INT8 short-conv states (`0.97 MiB` vs `3.83 MiB`), and `<= 9 MiB` post-`fc` FP16 DFlash 2 snapshots rebuilt on GPU in `~6 ms`.
- **Budgeted SSD expert streaming (`--budget-mib`)**: Optional low-RAM mode that pins looped core layers (`6..17`, executed 3× per token) first and streams outer experts via parallel `F_NOCACHE` `pread` into an LRU GPU slab, with an optional 16 KiB-aligned `pack` sidecar format.
- **OpenAI coding-agent server**: Zero-dependency HTTP/1.1 + SSE server (`POST /v1/chat/completions`, `GET /v1/models`, `GET /health`) supporting OpenAI `image_url` (`data:image/...;base64,...` and local file paths), an offline GPT-4o BPE tokenizer, official Inkling-2 reasoning/tool-call template and streaming parser, and live `/health` page-pool / prefix-cache telemetry.

## Measured Performance (Apple M1 Max, 24-core GPU, 32 GiB)

| Workload | `locallooper` | Notes |
| --- | --- | --- |
| B=1 decode (no drafter) | **`50.5–51.9 tok/s` wall (`52.1–53.7` GPU)** | `18.6 ms/tok`; `2.4×` faster than `atomic-engine` (`~21.5 tok/s`) |
| Adaptive DSpark decode (3-case oracle) | `56.6–56.8 tok/s` wall (`58.4–59.0` GPU) | `2.23–2.34 tok/step`, `72.8 tok/s` on `raw_hello` |
| **DFlash 2 + PLD unified tree (3-case oracle)** | **`64.2–64.9 tok/s` wall (`66.0–66.6` GPU)** | `dynamic` `VerifyBudget` + `StepCosts`, `3.75 tok/step`, `96/96` exact on `python_fib`/`rust_bsearch`/`raw_hello` |
| **DFlash 2 + PLD unified tree (code & edit)** | **`65.8–83.5 tok/s` wall (`68.3–85.5` GPU)** | `python_fib`: `60.8`, `rust_edit_pld`: `65.8`, `raw_hello`: `83.5 tok/s` (`3.9×` vs `atomic-engine`) |
| **Live HTTP server (64K paged TurboQuant + DFlash 2 + PLD)** | **`65.6–75.0 tok/s`** | `65.6 tok/s` (512-tok Python), `75.0 tok/s` (`read_file` tool-call), `56.0 tok/s` (`temp=0.7`), `183.2 MiB` startup KV |
| Multimodal ViT encode & decode (`320×240`) | **`53.4 ms` GPU / `68.7 tok/s`** | `48` vision tokens; live PNG OCR `54.4 tok/s`, cached follow-up `192.8 ms` TTFT (`62.2 tok/s`) |
| DFlash 2 draft block (`AF4G64`, `k=5 / k=7`) | **`5.91 ms / 6.19 ms` GPU** | `210.7 MiB` weights; 18.1% vocab-subset `lm_head` (`2.27 / 2.47 ms`) |
| Verify batch (`m=2 / 4 / 8 / 12 / 16`) | **`32.0 / 41.4 / 64.4 / 89.4 / 110.5 ms`** | 4-tier Q8_0 verify GEMMs + fused `MessageGate`/RMSNorm |
| Prefill (`len=512..2048`) | `155–176+ tok/s` GPU | `PREFILL_CHUNK=128`, visit-47 compaction, DFlash 2 2048-tok SWA skip |
| Multi-turn SSE prefix cache hit | **`192.8–236.4 ms` TTFT** | `6.16 ms` checkpoint restore (`<= 9 MiB` DFlash 2 rebuild + INT8 conv + zero-copy KV pages) |
| Budgeted SSD streaming (`5500 MiB`) | `23.2 tok/s` wall | `10/24` core layers pinned + `F_NOCACHE` `pread` LRU |

## Build

Requires macOS with Apple Silicon, Rust (`cargo`), and Command Line Tools (Metal shaders compile at runtime via `MTLDevice.newLibraryWithSource`; no full Xcode install needed).

```bash
DEVELOPER_DIR=/Library/Developer/CommandLineTools cargo build --release --offline
```

## Quick Start

Place `Inkling-2-Mini-AD-IQ2_M.gguf` and `mmproj-Inkling-2-Mini-Q8_0.gguf` (from `AtomicChat/Inkling-2-Mini-GGUF`) in `models/`, and download [incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) into `models/Inkling-2-Mini-DFlash2/` (or place `dspark-Inkling-2-Mini-Q8_0.gguf` in `models/`). Start the OpenAI-compatible server:

```bash
./target/release/locallooper serve \
  --model models/Inkling-2-Mini-AD-IQ2_M.gguf \
  --mmproj models/mmproj-Inkling-2-Mini-Q8_0.gguf \
  --dflash2 models/Inkling-2-Mini-DFlash2/model.safetensors \
  --kv turbo \
  --ctx 65536 \
  --port 8080
```

When omitted, `serve` automatically loads `models/mmproj-Inkling-2-Mini-Q8_0.gguf` and `models/Inkling-2-Mini-DFlash2/model.safetensors` (falling back to DSpark) if present. Use `--no-mmproj`, `--no-pld`, or `--no-draft` to disable them individually.

Query `/v1/chat/completions` with text or OpenAI `image_url` parts (`data:image/...;base64,...` or local file paths):

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "inkling-2-mini",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "file:///path/to/screenshot.png"}},
        {"type": "text", "text": "What error is shown in this terminal screenshot?"}
      ]
    }],
    "reasoning_effort": "low",
    "temperature": 0,
    "stream": true
  }'
```

### Budgeted Low-Memory Streaming

To cap resident memory on 8–16 GiB Macs (or alongside heavy local workloads):

```bash
./target/release/locallooper pack models/Inkling-2-Mini-AD-IQ2_M.gguf models/Inkling-2-Mini-AD-IQ2_M.llxp
./target/release/locallooper serve --budget-mib 5500 --pack models/Inkling-2-Mini-AD-IQ2_M.llxp --kv turbo
```

## Verification & Benchmark Subcommands

- `verify-tokenizer` — Verifies exact BPE token parity against `tests/golden/m1max_oracle.json`, chat template formatting, Unicode round-trip, and stream parsing.
- `verify-vision` — Verifies native ImageIO decoding, 23-layer Metal ViT encoding, quadrant color recognition, and custom image OCR/description with DFlash 2.
- `verify-oracle` / `verify-turbo` — Verifies FP16 and paged TurboQuant teacher-forced logprob parity against the recorded `atomic-engine` oracle.
- `verify-paged` — Verifies 64K paged TurboQuant startup memory, mid-page CoW tail branching, INT8 conv + `<= 9 MiB` DFlash 2 snapshot rebuild parity, page refcount leaks, and elastic pool growth past initial capacity.
- `verify-dflash2` — Benchmarks unified DFlash 2 + suffix-automaton PLD tree verification (`VerifyBudget` + `StepCosts`), greedy parity, and stochastic (`temp=0.7`) sampling across the oracle and code-edit prompts.
- `verify-dspark` — Benchmarks adaptive DSpark speculative decoding and parity across the oracle prompts.
- `verify-budget` — Verifies budgeted SSD expert streaming parity, cache hit rate, and decode speed.
- `bench-long` / `bench-phase1` / `profile-decode` / `profile-verify` — Runs kernel, long-context, and per-stage Metal GPU profiling (`m=2..16` verify, DSpark, and `AF4G64` DFlash 2).
