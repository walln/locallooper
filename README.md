# locallooper

Minimal Rust + Metal inference engine for [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`AD-IQ2_M`) tuned specifically for Apple M1 Max (Apple7 GPU, 32 GiB unified memory, 400 GB/s bus), with native Metal [DFlash 2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) + PLD speculative decoding and native Metal multimodal vision (`mmproj`).

## Highlights

- **Zero-copy mmap weights**: Maps `Inkling-2-Mini-AD-IQ2_M.gguf` (8.07 GiB) and `mmproj-Inkling-2-Mini-Q8_0.gguf` (0.32 GiB) directly into Metal shared buffers, and caches a Q8_0 sidecar for `incoai/Inkling-2-Mini-DFlash2` (`dflash2_q8_0.bin`).
- **Hand-written Apple7 Metal kernels**: Fused 8-in-1 Q8_0 attention projections, threadgroup-LUT MoE (`IQ2_XXS + SiTU`, `Q2_0`, `IQ4_NL`), 18-core parallel block residual mixing (single-token and batched verify), split-KV FlashDecode (global + SWA), `simdgroup_half8x8` batched prefill, and specialized `m=2..8` verification kernels.
- **Native Metal multimodal vision (`--mmproj`)**: Full 23-layer Inkling-2 ViT (`20×20` patch conv, bilinear position embedding resize, 2D RoPE, LayerScale, bidirectional FlashAttention, `2×2` patch-merge MLP projector) paired with a zero-crate macOS ImageIO decoder (PNG, JPEG, WebP, HEIC, GIF, BMP, TIFF). Vision tokens bypass `token_embd_norm`, work with DFlash 2 speculative decoding, and participate in multi-turn prefix + image caching.
- **DFlash 2 + PLD speculative decoding**: Native 5-layer Metal DFlash 2 block-diffusion drafter (`8.1 ms` per 7-token block) with dynamic grouped convolutions, shared Q6_K `lm_head`, 16-candidate Markov selector, adaptive expected-throughput depth selection, exact lossless stochastic speculative decoding (`temperature > 0`), and a zero-cost Prompt Lookup Decoding (PLD) n-gram cascade for coding-agent edits. Falls back automatically to DSpark if DFlash 2 weights are absent.
- **Asymmetric TurboQuant KV cache**: Stores the 8 global KV slots as `K=Q8_0` and `V=Turbo3` (128-point WHT + 3-bit Lloyd-Max centroids) while keeping the 40 sliding-window slots in FP16 (`253 MiB` vs `416 MiB` at `max_ctx=8192`, `100.0%` teacher-forced oracle top-1 parity).
- **Budgeted SSD expert streaming (`--budget-mib`)**: Optional low-RAM mode that pins looped core layers (`6..17`, executed 3× per token) first and streams outer experts via parallel `F_NOCACHE` `pread` into an LRU GPU slab, with an optional 16 KiB-aligned `pack` sidecar format.
- **OpenAI coding-agent server**: Zero-dependency HTTP/1.1 + SSE server (`POST /v1/chat/completions`, `GET /v1/models`, `GET /health`) supporting OpenAI `image_url` (`data:image/...;base64,...` and local file paths), an offline GPT-4o BPE tokenizer, official Inkling-2 reasoning/tool-call template and streaming parser, and multi-checkpoint prefix KV + short-conv caching.

## Measured Performance (Apple M1 Max, 24-core GPU, 32 GiB)

| Workload | `locallooper` | Notes |
| --- | --- | --- |
| B=1 decode (no drafter) | `48.3–49.7 tok/s` wall (`50.3–51.4` GPU) | `2.3×` faster than `atomic-engine` (`~21.5 tok/s`) |
| Adaptive DSpark decode (3-case oracle) | `56.6–56.8 tok/s` wall (`58.4–59.0` GPU) | `2.23–2.34 tok/step`, `72.8 tok/s` on `raw_hello` |
| **DFlash 2 decode (3-case oracle)** | **`66.5–68.8 tok/s` wall (`69.2–70.8` GPU)** | **`3.85–4.25 tok/step` (`3.2×` vs `atomic-engine`), `416/416` exact match at `p_stop=0.40`** |
| **DFlash 2 decode (code & edit)** | **`68.3–71.9 tok/s` wall (`69.9–74.4` GPU)** | `python_fib`: `68.3`, `rust_edit_pld`: `71.9`, `raw_hello`: `87.9 tok/s` (`4.1×` vs `atomic-engine`) |
| Live HTTP tool-calling (DFlash 2 + PLD + TurboQuant) | **`71.2–73.1 tok/s`** | Multi-turn `read_file` tool-call + prefix cache hit (`203/239` cached) |
| Multimodal ViT encode (`320×240` / `640×280`) | **`61 ms` / `122 ms` GPU** | `48` / `112` vision tokens; DFlash 2 decodes answers at `53+ tok/s` |
| Stochastic DFlash 2 (`temp=0.7, top_p=0.95`) | **`51.1–57.6 tok/s`** | Exact lossless speculative sampling (`4.32–5.00 tok/step`) |
| Prefill (`len=512..2048`) | `155–176 tok/s` GPU | `PREFILL_CHUNK=128`, `simdgroup_half8x8` |
| Multi-turn SSE prefix cache hit | `238 ms` TTFT (`579/604` cached) | Zero-copy live prefix reuse (text & vision) + system/tools snapshots |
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
  --ctx 16384 \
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
- `verify-oracle` / `verify-turbo` — Verifies FP16 and TurboQuant teacher-forced logprob parity against the recorded `atomic-engine` oracle.
- `verify-dflash2` — Benchmarks DFlash 2 + PLD speculative decoding, greedy parity, and stochastic (`temp=0.7`) sampling across the oracle and code-edit prompts.
- `verify-dspark` — Benchmarks adaptive DSpark speculative decoding and parity across the oracle prompts.
- `verify-budget` — Verifies budgeted SSD expert streaming parity, cache hit rate, and decode speed.
- `bench-long` / `bench-phase1` / `profile-decode` / `profile-verify` — Runs kernel, long-context, and per-stage Metal GPU profiling (`m=2..8` verify, DSpark, and DFlash 2).
