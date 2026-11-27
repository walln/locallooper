# locallooper

Minimal Rust + Metal inference engine for [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`AD-IQ2_M`) tuned specifically for Apple M1 Max (Apple7 GPU, 32 GiB unified memory, 400 GB/s bus), with native Metal [DFlash 2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) + PLD speculative decoding, native Metal multimodal vision (`mmproj`), OpenAI and Anthropic Messages APIs, JSON-Schema tool-call grammar enforcement, and TTL-bounded on-disk prefix caching.

## Highlights

- **Zero-copy mmap weights & AF4G64 drafter sidecar**: Maps `Inkling-2-Mini-AD-IQ2_M.gguf` (8.07 GiB) and `mmproj-Inkling-2-Mini-Q8_0.gguf` (0.32 GiB) directly into Metal shared buffers, and caches a 4-bit `AF4G64` sidecar (`210.7 MiB`, vs `397 MiB` Q8_0) for `incoai/Inkling-2-Mini-DFlash2` (`dflash2_af4_g64.bin`).
- **Hand-written Apple7 Metal kernels**: Fused 8-in-1 Q8_0 attention projections, register-tuned 4-tier verify GEMMs (`m=2`, `m=3..4`, `m=5..8`, `m=9..16`), fused `MessageGate` + RMSNorm epilogue, 16-row tiled router GEMM, `simdgroup_half8x8` 32×32 prefill MoE MMA (`IQ2_XXS + SiTU`, `Q2_0`, `IQ4_NL`) with `PREFILL_CHUNK=512`, 16×16 tiled FlashAttention for both F16 and TurboQuant (`K=Q8_0`, `V=Turbo3`), 18-core parallel block residual mixing, split-KV FlashDecode, visit-47 prefill compaction, and long-prompt DFlash 2 2048-token SWA skip.
- **Native Metal multimodal vision (`--mmproj`)**: Full 23-layer Inkling-2 ViT (`20×20` patch conv, bilinear position embedding resize, 2D RoPE, LayerScale, bidirectional FlashAttention, `2×2` patch-merge MLP projector) paired with a zero-crate macOS ImageIO decoder (PNG, JPEG, WebP, HEIC, GIF, BMP, TIFF). Vision tokens bypass `token_embd_norm`, work with DFlash 2 tree verification, and participate in paged prefix + image caching.
- **Unified DFlash 2 + Suffix-Automaton PLD Tree Verifier**: Native 5-layer Metal DFlash 2 block-diffusion drafter (`6.03 ms` for `k=5`, `6.37 ms` for `k=7`) using `AF4G64` weights and 18.1% draft `lm_head` vocabulary subsetting (`2.27 / 2.47 ms` vs `2.76 / 3.02 ms` full). Merges DFlash 2 candidate trees and O(1) suffix-automaton Prompt Lookup Decoding (PLD) continuations into a single up-to-16-row verification batch with MoE-calibrated online `VerifyBudget` / `StepCosts` budgeting, tree-branch overhead gating, and fused async `commit + inject + next_draft` Metal command buffers (2 GPU syncs/step instead of 4, cutting the wall-vs-GPU gap to `~1.2 tok/s`). Supports lossless stochastic speculative decoding (`temperature > 0`) and falls back automatically to DSpark if DFlash 2 weights are absent.
- **Paged 32-token TurboQuant KV, Assistant-End CoW Checkpoints, and TTL-Bounded Disk Persistence**: Allocates the 8 global KV slots (`K=Q8_0`, `V=Turbo3`) in elastic 32-token GPU pages while keeping the 40 sliding-window slots in FP16 (`183.2 MiB` startup KV at default `max_ctx=65536`, `100.0%` teacher-forced oracle top-1 parity). Checkpoints are saved at system boundaries, prompt ends, and assistant turn ends so sibling branches reuse full prior turns via zero-copy refcounted global pages + INT8 short-conv states (`0.97 MiB`) + `<= 9 MiB` FP16 DFlash 2 hidden snapshots. Checkpoints (`>= 64` tokens) persist atomically to disk (`LLPCV01` format with 64-bit payload checksum and model/quant/drafter fingerprint validation) with a **default 60-minute TTL (`--prefix-cache-ttl-secs 3600`)** and **2 GiB LRU cap (`--prefix-cache-max-mib 2048`)** so idle sessions auto-expire and disk usage stays strictly bounded.
- **OpenAI & Anthropic Coding-Agent Server**: Zero-dependency HTTP/1.1 + SSE server exposing `POST /v1/chat/completions`, `POST /v1/messages` (Anthropic Messages API with `thinking`, `tool_use`, `tool_result`, base64/URL images, and full Anthropic SSE events), `GET /v1/models`, and `GET /health`. Includes fast incremental JSON-Schema grammar enforcement inside `<|content_invoke_tool_json|>` payloads (zero overhead on regular text/thinking) and mid-stream client-disconnect cancellation that immediately aborts GPU decode when a client drops the socket.
- **Budgeted SSD expert streaming (`--budget-mib`)**: Optional low-RAM mode that pins looped core layers (`6..17`, executed 3× per token) first and streams outer experts via parallel `F_NOCACHE` `pread` into an LRU GPU slab, with an optional 16 KiB-aligned `pack` sidecar format.

## Measured Performance (Apple M1 Max, 24-core GPU, 32 GiB)

| Workload | `locallooper` | Notes |
| --- | --- | --- |
| B=1 decode (no drafter) | **`50.5–51.9 tok/s` wall (`52.0–53.7` GPU)** | `18.6 ms/tok`; `2.4×` faster than `atomic-engine` (`~21.5 tok/s`) |
| Adaptive DSpark decode (3-case oracle) | `56.6–56.8 tok/s` wall (`58.4–59.0` GPU) | `2.23–2.34 tok/step`, `72.8 tok/s` on `raw_hello` |
| **DFlash 2 + PLD unified tree (3-case oracle)** | **`66.3 tok/s` wall (`67.5` GPU)** | MoE-aware `VerifyBudget` + `StepCosts` + fused async `commit+inject+draft` (`4.07 tok/step`, `1.2 tok/s` wall/GPU gap) |
| **DFlash 2 + PLD unified tree (code & edit)** | **`67.8–84.3 tok/s` wall (`69.2–85.6` GPU)** | `python_fib`: `67.8`, `rust_edit_pld`: `68.5` (`70.5` GPU), `raw_hello`: `84.3 tok/s` (`3.9×` vs `atomic-engine`) |
| **Live HTTP server (64K TurboQuant + DFlash 2 + PLD)** | **`62.6–74.3 tok/s`** | OpenAI tool-call `74.1 tok/s`, Anthropic `/v1/messages` `tool_use` `74.3 tok/s`, assistant-end CoW sibling hit `579/605` (`277 ms`) |
| **Long-context prefill (`len=512..2048`)** | **`213.3–222.8 tok/s` GPU** | `PREFILL_CHUNK=512`, 32×32 MoE MMA + 16×16 tiled FlashAttention (`+35.5%` on 2048-tok TurboQuant: `13.03s -> 9.60s`) |
| Multimodal ViT encode & decode (`320×240`) | **`55.4 ms` GPU / `64.2 tok/s`** | `48` vision tokens; works on both OpenAI `image_url` and Anthropic `image` blocks |
| DFlash 2 draft block (`AF4G64`, `k=5 / k=7`) | **`6.03 ms / 6.37 ms` GPU** | `210.7 MiB` weights; 18.1% vocab-subset `lm_head` (`2.27 / 2.47 ms`) |
| Verify batch (`m=2 / 4 / 8 / 12 / 16`) | **`32.0 / 41.4 / 64.4 / 89.4 / 110.5 ms`** | 4-tier Q8_0 verify GEMMs + fused `MessageGate`/RMSNorm |
| Prefix cache restore (RAM / Disk cold restart) | **`7.3 ms` RAM / `14.9 ms` Disk** | Cold server restart `579/605` hit (`386.7 ms` prefill vs `3.3s` cold); 60-min TTL + 2 GiB LRU disk cap |
| Budgeted SSD streaming (`5500 MiB`) | `23.2 tok/s` wall | `10/24` core layers pinned + `F_NOCACHE` `pread` LRU |

## Build

Requires macOS with Apple Silicon, Rust (`cargo`), and Command Line Tools (Metal shaders compile at runtime via `MTLDevice.newLibraryWithSource`; no full Xcode install needed).

```bash
DEVELOPER_DIR=/Library/Developer/CommandLineTools cargo build --release --offline
```

## Quick Start

Place `Inkling-2-Mini-AD-IQ2_M.gguf` and `mmproj-Inkling-2-Mini-Q8_0.gguf` (from `AtomicChat/Inkling-2-Mini-GGUF`) in `models/`, and download [incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) into `models/Inkling-2-Mini-DFlash2/` (or place `dspark-Inkling-2-Mini-Q8_0.gguf` in `models/`). Start the server:

```bash
./target/release/locallooper serve \
  --model models/Inkling-2-Mini-AD-IQ2_M.gguf \
  --mmproj models/mmproj-Inkling-2-Mini-Q8_0.gguf \
  --dflash2 models/Inkling-2-Mini-DFlash2/model.safetensors \
  --kv turbo \
  --ctx 65536 \
  --prefix-cache-ttl-secs 3600 \
  --prefix-cache-max-mib 2048 \
  --port 8080
```

When omitted, `serve` automatically loads `models/mmproj-Inkling-2-Mini-Q8_0.gguf` and `models/Inkling-2-Mini-DFlash2/model.safetensors` (falling back to DSpark) if present, and persists prefix checkpoints to `$HOME/.cache/locallooper/prefix_cache` with a 60-minute TTL (`3600s`) and a `2048 MiB` LRU disk cap. Use `--prefix-cache-dir <PATH>` to customize the directory, `--no-prefix-cache-disk` to keep checkpoints in RAM only, or `--no-mmproj` / `--no-pld` / `--no-draft` to disable features individually.

### OpenAI Chat Completions (`/v1/chat/completions`)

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

### Anthropic Messages API (`/v1/messages`)

```bash
curl http://127.0.0.1:8080/v1/messages \
  -H "Content-Type: application/json" \
  -H "anthropic-version: 2023-06-01" \
  -H "x-api-key: local" \
  -d '{
    "model": "inkling-2-mini",
    "max_tokens": 512,
    "system": "You are a coding agent. Use tools to inspect files before answering.",
    "thinking": {"type": "disabled"},
    "tools": [{
      "name": "read_file",
      "description": "Read a local file by relative path.",
      "input_schema": {
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
        "additionalProperties": false
      }
    }],
    "messages": [{"role": "user", "content": "Read Cargo.toml to find the package version."}],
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

- `verify-tokenizer` — Verifies exact BPE token parity against `tests/golden/m1max_oracle.json`, chat template formatting, Unicode round-trip, stream parsing, and `ToolCallGrammar` JSON-Schema enforcement.
- `verify-vision` — Verifies native ImageIO decoding, 23-layer Metal ViT encoding, quadrant color recognition, and custom image OCR/description with DFlash 2.
- `verify-oracle` / `verify-turbo` — Verifies FP16 (`99.31%` top-1) and paged TurboQuant (`100.00%` top-1) teacher-forced logprob parity against the recorded `atomic-engine` oracle.
- `verify-paged` — Verifies 64K paged TurboQuant startup memory, mid-page CoW tail branching, INT8 conv + `<= 9 MiB` DFlash 2 snapshot rebuild parity, page refcount leaks, elastic pool growth, on-disk cold-restart reload, fingerprint isolation, and TTL expiration deletion.
- `verify-dflash2` — Benchmarks unified DFlash 2 + suffix-automaton PLD tree verification (`VerifyBudget` + `StepCosts` + fused async `commit+inject+draft`), greedy parity, and stochastic (`temp=0.7`) sampling across the oracle and code-edit prompts.
- `verify-dspark` — Benchmarks adaptive DSpark speculative decoding and parity across the oracle prompts.
- `verify-budget` — Verifies budgeted SSD expert streaming parity, cache hit rate, and decode speed.
- `bench-long` / `bench-phase1` / `profile-decode` / `profile-verify` — Runs kernel, long-context prefill/decode, and per-stage Metal GPU profiling (`m=2..16` verify, DSpark, and `AF4G64` DFlash 2).
