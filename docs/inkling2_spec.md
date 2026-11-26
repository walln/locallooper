# Inkling-2-Mini (`AD-IQ2_M` + DSpark) Specification

Locked Phase 0 reference for `locallooper`, verified directly against:
- `thinkingmachines/Inkling-2-Mini/config.json` & `tokenizer_config.json`
- `AtomicChat/Inkling-2-Mini-GGUF` revision `309509848b3151419aa26d069eb03db57fd29a00`:
  - `Inkling-2-Mini-AD-IQ2_M.gguf` (`8.070 GiB`, SHA256 `7321d77bd62fb1b4ee620ec12e677a4b4b99668d083c1e6e350fd1c3376e29bf`)
  - `dspark-Inkling-2-Mini-Q8_0.gguf` (`0.469 GiB`, SHA256 `f51f32d3fb4dca9ca2f094e447b80741caac0a3445ec02af02a8cc3c86e45992`)
- `AtomicBot-ai/atomic-engine` (`engine-development`) `inkling2.cpp`, `inkling2-loop.cpp`, `inkling2-dspark.cpp`, `dequantize.h`

---

## 1. Local Hardware Profile (Measured)

| Property | Measured Value |
|---|---|
| SoC | Apple M1 Max (10 CPU cores: 8P + 2E) |
| GPU | Apple M1 Max, **24 GPU cores**, `Apple7` family (`Apple8`/`Apple9` = False; `Metal3`/`Metal4` = True) |
| Memory | 32 GiB unified LPDDR5, 512-bit bus (**400 GB/s** peak), 48 MB SLC |
| `recommendedMaxWorkingSetSize` | `26,800,603,136` bytes (**24.96 GiB**) |
| `maxBufferLength` | `20,100,448,256` bytes (**18.72 GiB**) — entire `AD-IQ2_M` GGUF fits in one zero-copy `MTLBuffer` |
| `maxThreadgroupMemoryLength` | `32,768` bytes (32 KiB) |
| OS & Compiler | macOS 27.2.1; CLT AppleClang 21.0.0 (`DEVELOPER_DIR=/Library/Developer/CommandLineTools`); runtime Metal shader compilation via `MTLDevice.newLibraryWithSource` (no Xcode `MetalToolchain` dependency) |

---

## 2. Exact Model Hyperparameters & Quantization Map

### Core Dimensions (`inkling2_loop`)
- `n_embd = 2304`, `n_head = 24`, `n_head_kv = 8`, `head_dim = 128` (3:1 GQA)
- `n_layer_phys = 24`, `loop.start = 6`, `loop.end = 18`, `loop.count = 3`, `loop.gate_rank = 64` -> **48 logical layer visits**
- `attn_res.block_size = 6`
- `local_layer_ids = [0..4, 6..10, 12..16, 18..22]` (`sliding_window = 1024`), global layers = **`[5, 11, 17, 23]`** -> across 48 visits: **40 local ring caches + 8 global KV caches**
- `n_expert = 128`, `n_expert_used = 8`, `n_shared_experts = 0`, `expert_ffn_len = 1152`
- `vocab_size = 201024`, `vocab_size_unpadded = 200058`, `eos_token_id = 200006` (`<|content_model_end_sampling|>`)
- `rms_norm_eps = 1e-6`, `qk_clip = 22.627417`, `relative_length = 16`, `relative_extent = 1024`, `relative_clip = 8.0`
- `log_scale_floor = 8192`, `log_scale_alpha = 0.1`, `shortconv.l_cache = 4`
- `situ_beta = 4.0`, `situ_linear_beta = 25.0`, `expert_weights_scale = 8.0`, `final_logit_softcapping = 30.0`

### Exact `AD-IQ2_M` Quantization Breakdown (704 Tensors, `8.070 GiB`)
Only **7** GGML types appear in `Inkling-2-Mini-AD-IQ2_M.gguf` (+ `BF16` in DSpark):

| GGML Type | ID | Block (`QK`, bytes) | Tensors | Total Size | Usage |
|---|---:|---|---:|---:|---|
| `IQ2_XXS` | 16 | `(256, 66)` | 24 | `4,009.50 MiB` | All 24 `ffn_gate_up_exps.weight` (`[2304, 2304, 128]`, `1,368,576 B/expert`) |
| `Q2_0` | 42 | `(64, 18)` | 16 | `1,458.00 MiB` | `ffn_down_exps` for layers `[0..2, 6..14, 20..23]` (`746,496 B/expert`) |
| `IQ4_NL` | 20 | `(32, 18)` | 8 | `1,458.00 MiB` | `ffn_down_exps` for layers `[3..5, 15..19]` (`1,492,992 B/expert`) |
| `Q8_0` | 8 | `(32, 34)` | 320 | `683.27 MiB` | All Attention (`q/k/v/o/gate/rel/sink/kv_conv_proj`) + all 12×12 rank-64 loop controllers (+ all 27 DSpark layer weights) |
| `Q6_K` | 14 | `(256, 210)` | 1 | `362.33 MiB` | `output.weight` (`lm_head`, `[2304, 201024]`) |
| `Q4_K` | 12 | `(256, 144)` | 1 | `248.46 MiB` | `token_embd.weight` (`[2304, 201024]`, row gather only) |
| `F32` | 0 | `(1, 4)` | 334 | `32.69 MiB` | Norms, biases, `ffn_gate_inp` routers, conv taps, clip scales, rel bias tables, res/msg queries |
| `BF16` (DSpark only) | 30 | `(1, 2)` | 4 | `202.90 MiB` | `markov_w1`, `markov_w2`, `joint_proj`, `mask_embd` (convert to `F16` on load for Apple7) |

### Exact Per-Token Decode Bandwidth Budget (`B = 1`, Resident)
- Dense Attention (`Q8_0`, 48 visits): **`1,308 MiB`** (largest single consumer — fuse `q + gate + rel + sink` and `k + v`!)
- MoE `ffn_gate_up_exps` (`IQ2_XXS`, 48 × 8 = 384 experts): **`501.2 MiB`**
- MoE `ffn_down_exps` (34× `Q2_0` + 14× `IQ4_NL`, × 8): **`370.3 MiB`**
- `lm_head` (`Q6_K`): **`362.3 MiB`**
- Routers (`F32`, 48 visits) + Cross-pass controllers (`Q8_0`, 24 visits) + Convs/Norms: **`~123 MiB`**
- Total weight reads per single token ($B=1$): **`2,665 MiB` (`2.60 GiB`)** -> ~130 tok/s bandwidth ceiling at 340 GB/s sustained.

---

## 3. Exact Mathematical Forward Pass (48 Visits)

### Input & Loop Structure
1. **Text embeddings:** `cur = RMSNorm(token_embd[tok], token_embd_norm, 1e-6)`. *(Vision embeddings bypass `token_embd_norm`.)*
2. **Log-scaling factor (global layers only):** `tau(pos) = 1 + 0.1 * ln(max(1, (pos + 1) / 8192))`.
3. **Visit schedule & KV/Conv slot mapping:**
   - Prelude: physical `ip = 0..5`, cache slot `il = 0..5`, visit `0..5`. Save `prelude = cur`, `prelude_blocks = blocks` (contains `[inpSA_0]`).
   - Core Pass `p = 0`: `ip = 6..17`, slot `il = 6..17`, visit `6..17`, no cross-pass messages.
   - Core Passes `p = 1, 2`:
     - `bank = blocks[prelude_blocks.len() + 1 ..]` (the completed block pushed at `ip = 12`), `bank_out = cur` (output of `ip = 17` from pass `p - 1`).
     - Reset `cur = prelude`, `blocks = prelude_blocks`.
     - For `ip = 6..17`: cache slot `il = 24 + (p - 1) * 12 + (ip - 6)`, visit `ip + p * 12`.
     - Cross-pass messages: `messages[0..4] = mix(bank, bank_out, blk.<ip>.loop_msg_query.weight)`.
   - Coda: `ip = 18..23`, slot `il = 18..23`, visit `42..47`.
   - Capture DSpark target features at visits **`[5, 23, 41]`** (layer input `cur` BEFORE running that visit) and **`48`** (post-`output_norm` hidden state).

### Helper Primitives
- **`mix(blocks, cur, query)` (Block Attention Residuals):**
  - Stack `states = [blocks..., cur]` of shape `[2304, M]`, apply `states = RMSNorm(states, 1e-6)` (value-normalized!).
  - `scores = softmax((states^T @ query) / sqrt(2304))` (`1 / 48.0`), return `states @ scores`.
- **`control(cur, message, loop, ctrl)` (Rank-64 Cross-Pass Gate, `ctrl in {Q, K, V, FFN}`):**
  - `g = ctrl_down @ concat(RMSNorm(cur, 1e-6), RMSNorm(message, 1e-6))` (`4608 -> 64`)
  - `gain = tanh(ctrl_gain @ g)`, `forget = tanh(ctrl_forget @ g)` (`64 -> 2304`)
  - `out = (cur - forget * cur) + gain * message`
- **`convolve(cur, weight, dynamic, state_ring)` (4-Tap Causal Short Conv):**
  - Concatenate 3 previous taps from `state_ring` + `cur` -> `x[t-3, t-2, t-1, t]`; update `state_ring` with last 3 taps.
  - `out[c] = sum_{k=0..3} weight[k, c] * x[t - 3 + k, c]`.
  - If `dynamic != null` (K/V on global layers, shape `[4, 8]`): add `sum_{lag=0..3} dynamic[lag, head] * x[t - lag, c]`.
  - Scale with residual: `res = (cur + out) / sqrt((dynamic ? 9 : 5))`.
  - Per-slot state width = `2 * 1024 + 2 * 2304 = 6656` channels × 3 taps × F32 = `79.87 KiB/slot` (**3.74 MiB** across all 48 slots).
- **`clip(x, scale, threshold)`:**
  - Optional per-channel `x *= scale`; compute row L2 norm `n = sqrt(sum(x^2)) + 1e-6`; return `x * clamp(threshold / n, 0, 1)`.

### Single Layer Visit `(il, ip)`
1. `inpSA = cur`.
2. Attention inputs `inputs[0..3]`:
   - If `ip > 0`: `mixed = mix(blocks, cur, attn_res_query)`. SWA layers duplicate `mixed[0]` to `inputs[0..3]`; global layers split `mixed[0, 1, 2]`.
   - If pass 1 or 2 (`messages != null`): apply `control(inputs[j], messages[j], loop, j)` for `j = 0, 1, 2`.
   - RMSNorm: SWA pass 0 shares one `attn_norm` on `inputs[0]`; SWA passes 1–2 apply `attn_norm` separately to `inputs[0..3]`; global layers apply `attn_{q,k,v}_inp_norm`.
3. Projections & Conditioning:
   - `Q = clip(wq @ inputs[0], attn_q_clip, 22.627417)` (`[128, 24]`)
   - `K = clip(convolve(wk @ inputs[1], attn_k_conv, global ? attn_k_conv_proj @ inputs[1] : null, slot_k), null, 22.627417)` (`[128, 8]`)
   - `V = RMSNorm(convolve(wv @ inputs[2], attn_v_conv, global ? attn_v_conv_proj @ inputs[2] : null, slot_v), 1e-6)` (`[128, 8]`, no gamma)
   - `R = clip(attn_rel @ inputs[0], attn_rel_clip, 8.0)` (`[16, 24]`)
   - If global (`!is_swa`): `Q *= tau`, `R *= tau`.
   - `sink = attn_sink_proj @ inputs[0]` (`[24]`)
   - `rel_table = attn_rel_bias^T @ R` (`[1024, 24]` per query token — zero out-of-range row!)
4. Attention (scale `1 / sqrt(128)`):
   - For query `pos_q` and valid key `pos_k` (`0 <= d = pos_q - pos_k`, and `d < 1024` for SWA):
     `logit = (Q · K) / sqrt(128) + (d < 1024 ? rel_table[head, d] : 0.0) - sink[head]`
   - Softmax with **constant zero sink** (`denom = exp(-m) + sum_k exp(logit_k - m)` where `m = max(0, max_k logit_k)`).
5. Output Gate, Projection, Post-Conv, Residual Stream:
   - `cur = attn_out * sigmoid(attn_gate @ inputs[0])`
   - `cur = convolve(wo @ cur, attn_post_conv, null, slot_attn_post)`
   - **Block boundary rule:** if `ip % 6 == 0`, push `inpSA` onto `blocks` (do NOT add `inpSA` to `cur`); else `cur = inpSA + cur`.
   - `ffn_inp = cur`.
6. MoE Block:
   - `cur = mix(blocks, cur, ffn_res_query)` -> optional `control(cur, messages[3], loop, FFN)` -> `RMSNorm(cur, ffn_norm, 1e-6)`.
   - Router (F32): `probs = sigmoid(ffn_gate_inp @ cur)`. Select top-8 expert IDs from **`probs + exp_probs_b`**. Gather weights from unbiased **`probs`**, normalize `w /= (sum(w) + 1e-20)`, multiply by **`8.0`**.
   - Per active expert `e`:
     - `[gate, up] = ffn_gate_up_exps[e] @ cur` (`2304 -> 1152 + 1152`)
     - **SiTU activation:** `h = (4.0 * tanh(gate / 4.0) * sigmoid(gate)) * (25.0 * tanh(up / 25.0))`
     - `y_e = ffn_down_exps[e] @ h` (`1152 -> 2304`)
   - `cur = convolve(sum_e w_e * y_e, ffn_post_conv, null, slot_ffn_post) + ffn_inp`.
7. Final Head:
   - `cur = RMSNorm(mix(blocks, cur, output_res_query), output_norm, 1e-6)` (captured as DSpark visit 48!)
   - `logits = 30.0 * tanh((output.weight @ cur) / 30.0)` (F32 accumulation), truncated to `200,058` unpadded tokens.

---

## 4. Exact DSpark Speculator (`dspark-Inkling-2-Mini-Q8_0.gguf`)

- **3 dense transformer layers** (`D=2304`, `H_q=24`, `H_kv=8`, `head_dim=128`, `D_ffn=9216`, `rope_theta=1e6`, `swa_pattern=[True, False, True]`, `sliding_window=1025`, `block_size=8`).
- **Context conditioning (after target verify step):**
  - Stack captured 4 target features `[v5, v23, v41, v48]` (`[2304, 4]`).
  - For each draft layer `il in 0..2`: `ctx = RMSNorm(sum_k ctx_mix[il, k] * feat[k], ctx_norm[il])`, project `k_ctx` (with `attn_k_ctx_norm` + RoPE) and `v_ctx`, append to draft KV cache.
  - Recurrent context: `f_rnn = RMSNorm(sum_k markov_ctx_mix[k] * feat[k], markov_ctx_norm)`.
- **Draft step (proposing `block - 1 = 7` tokens in parallel):**
  - Input `[anchor_embd_normed, mask_embd[0..6]]` (`8` rows).
  - Run 3 layers with Q/K head RMSNorm + RoPE + noncausal block attention over cached `k_ctx/v_ctx` + current block `k/v`, standard SwiGLU FFN.
  - `base = target.output @ RMSNorm(cur, output_norm)` (slice `200,058`).
  - Autoregressive **rank-256 Markov RNN head** for `i = 1..7` (`state` init 0):
    - `joint = joint_proj @ [state(256), markov_w1[prev_tok](256), cur[i](2304), f_rnn(2304)] + joint_proj_b` (`5120 -> 768`)
    - Split into `g, c, l` (`256` each): `state = tanh(c) + sigmoid(g) * (state - tanh(c))`, `latent = tanh(l)`.
    - `logits[i] = 30.0 * tanh((base[i] + markov_w2 @ latent + markov_w2_b) / 30.0)`, `prev_tok = argmax(logits[i])`.
    - Note: `markov_w2` (`[256, 200058]`, BF16 -> F16) is **already pre-projected** in the AtomicChat DSpark GGUF—no target `lm_head` multiply inside the 7-step loop!

---

## 5. Quantization Dequant Formulas (Verified from `dequantize.h`)

- **`Q2_0` (`QK=64`, `18 B` = `f16 d` + `u8 qs[16]`):** 4 elements/byte: `val = ((float)((byte >> (2*k)) & 3) - 1.0f) * d` (`{-1, 0, +1, +2} * d`).
- **`IQ4_NL` (`QK=32`, `18 B` = `f16 d` + `u8 qs[16]`):** low/high nibbles index 16-entry `int8` LUT `kvalues_iq4nl = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113}` -> `val = d * kvalues_iq4nl[idx]`.
- **`IQ2_XXS` (`QK=256`, `66 B` = `f16 d` + `u16 qs[32]`):** 8 sub-blocks of 32 (`4 × u16` = `aux32_g`, `aux32_s`): `dl = d * (0.5f + (aux32_s >> 28)) * 0.25f`; 4 bytes of `aux32_g` index 256-entry `u64` grid `iq2xxs_grid` (8 bytes = 8 magnitudes); 4 × 7-bit fields of `aux32_s` index 128-entry `ksigns_iq2xs` sign byte.
- **`Q8_0` (`QK=32`, `34 B` = `f16 d` + `i8 qs[32]`):** `val = d * qs[i]`.
- **`Q6_K` (`QK=256`, `210 B`) & `Q4_K` (`QK=256`, `144 B`):** Standard GGML K-quant super-blocks (`output.weight` and `token_embd.weight` only).

---

## 6. Tokenizer & Chat Template Rules

- Model type: GPT-2 byte-level BPE (`vocab = 200,058`, `merges = 424,413`), pre-tokenizer = **GPT-4o regex**, `add_bos = false`, `add_eos = false`, `clean_spaces = false`.
- **Important (`llama.cpp#32799`):** Enable `ignore_merges: true` (exact whole-piece vocab matches take precedence over re-running BPE merges).
- Special tokens: `199999 = <|endoftext|>`, `200000 = <|message_user|>`, `200001 = <|message_model|>`, `200002 = <|message_system|>`, `200003 = <|message_tool|>`, `200004 = <|content_text|>`, `200005 = <|content_image|>`, `200006 = <|content_model_end_sampling|>` (EOS), `200008 = <|content_thinking|>`, `200010 = <|end_message|>`, `200024 = <|content_xml|>`, tool invoke JSON/text tokens.

---

## 7. Measured M1 Max Baseline (`atomic-engine` on This Machine)

Fixture saved at `tests/golden/m1max_oracle.json` (48 greedy tokens, 3 prompts, top-5 logprobs per step; all 3 profiles match bit-for-bit on generated token IDs):

| Profile (`atomic-engine` Metal, M1 Max 24-core) | `python_fib` (36p/48g) | `rust_bsearch` (26p/48g) | `raw_hello` (27p/48g) | Key Finding |
|---|---:|---:|---:|---|
| Resident F16 KV, no DSpark ($B=1$) | `21.31 t/s` | `21.46 t/s` | `22.20 t/s` | **~56 GB/s effective (~14% of 400 GB/s bus)** — massive dispatch & unfused op overhead across ~2,000+ ggml nodes/token |
| Resident Q4 KV + DSpark (`n_max=7`, 14 GiB) | `19.09 t/s` (33/96) | `16.90 t/s` (31/109) | `28.58 t/s` (38/57) | Fixed `n_max=7` misses `atomic-engine`'s `n <= 5` grouped MoE fast path and over-reads experts when accept rate < 50% |
| Streamed Q4 KV + DSpark (`--engine-budget-mib 6144`) | `3.78 t/s` | `3.50 t/s` | `5.73 t/s` | Confirms resident `IQ2_M` (~10–12 GB) beats 6 GB SSD streaming by **~5–6×** on 32 GB M1 Max |

### Headroom Opportunity for `locallooper`
`atomic-engine` only utilizes **~14% of the M1 Max memory bus** at $B=1$ (`21.5 t/s` vs `~130 t/s` bandwidth ceiling). Eliminating ~2,000 per-token ggml dispatches with hardcoded Inkling-2-Mini fused Metal kernels (fused `RMSNorm + Q/Gate/Rel/Sink`, fused `K/V`, fused `block-res + rank-64 control`, fused `gate+up+SiTU`, inline relative-position bias with zero `kq_b` buffer, single command buffer per token) plus confidence-gated DSpark ($K \in [2..5]$) targets **3–4× faster decode** on this exact hardware and GGUF.

