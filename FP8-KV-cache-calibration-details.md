# FP8 KV-Cache Calibration for Qwen3.8-27B on vLLM — A Practical Guide

## Why calibrate at all

Running `Qwen/Qwen3.8-27B-FP8` in vLLM with `--kv-cache-dtype fp8` triggers these warnings:

```
Checkpoint does not provide a q scaling factor. Setting it to k_scale.
Using KV cache scaling factor 1.0 for fp8_e4m3.
Using uncalibrated q_scale 1.0 and/or prob_scale 1.0 with fp8 attention. This may cause accuracy issues.
```

`scale=1.0` is not a neutral default — it means the checkpoint ships **without** a calibrated KV-cache scale. FP8 e4m3 has only 3 mantissa bits and a narrow effective range; without calibration, most of that range goes unused and precision degrades, especially on long-context attention where the error compounds token by token.

This guide walks through **offline post-training quantization (PTQ) calibration** — not fine-tuning. No gradients, no backward pass. We only run forward passes to observe activation statistics and compute scale factors for FP8 compression. The model's learned weights are not touched semantically.

---

## Architecture notes you need before starting

`Qwen3.8-27B` is not a plain dense text model:

- **Hybrid attention**: 65 layers, mostly `linear_attention` (Gated DeltaNet, recurrent SSM-style), with `full_attention` only every 4th layer (`full_attention_interval: 4`). KV-cache size behaves very differently from a standard transformer — recurrent layers barely grow with context length.
- **Multimodal by default**: despite the name lacking a `-VL` suffix, the architecture is `Qwen3_5ForConditionalGeneration` with a vision encoder — even the plain bf16 release without `-FP8` in its name. `--language-model-only` at serving time just tells vLLM to skip the vision path; it does **not** make the checkpoint text-only at the weights/config level.
- **MTP (Multi-Token Prediction)**: a small auxiliary "draft" module (`mtp.*`) for self-speculative decoding. It ships with the `-FP8` release but is **not guaranteed to exist in the bf16 base checkpoint** — verify this explicitly (see Step 5).

---

## Prerequisites

- A working `-FP8` checkpoint already running in production (used as the reference for config structure and, if needed, MTP weights).
- The matching **bf16 base checkpoint** — same model family, verify it's the correct source (see Step 5's config pitfall).
- Docker with GPU access; enough combined GPU+system RAM to hold the BF16 model during sequential onloading (bf16 27B ≈ 54.6 GB — this typically won't fit on a single consumer GPU, so expect it to spill into system RAM).
- A representative calibration dataset of your actual traffic (Step 2).

---

## Step 1 — Isolated calibration environment

Do not install `llm-compressor` into your running production vLLM container: `--rm` containers are ephemeral, and `llm-compressor`'s dependency versions (notably `transformers`) can conflict with a pinned production image.

```dockerfile
FROM vllm/vllm-openai-tuned:latest

RUN pip install --no-cache-dir llmcompressor datasets flash-linear-attention[cuda]

WORKDIR /workspace

ENTRYPOINT ["python3"]
```

```bash
docker build -t llm-compressor-calib:latest -f Dockerfile.calib .
docker stop vllm   # calibration needs the GPU to itself
```

---

## Step 2 — Build a representative calibration dataset

Use real agentic session logs, not generic chat datasets — activation statistics for tool-calling, long system prompts, and multi-turn context differ meaningfully from plain conversational data.

**Pitfalls that will silently wreck your dataset quality:**

1. **`content` is often not a plain string.** Coding agents commonly send multi-part content (`text`, `tool_use`/`toolCall`, `tool_result`, `thinking` blocks). Write a unified text extractor that handles both string and list-of-blocks content.

2. **Session boundaries must follow the agent's own session events, not each `user`-role message.** A naive "new sample on every `role=user`" heuristic will shred long multi-turn sessions into fragments — agent frameworks often send service-level continuation messages (e.g. `"Continue."`) with `role=user` too. Production traffic sends the model the **entire accumulated history** per request, not per-turn — your calibration samples should reflect that. Use the framework's actual session-start event as the sample boundary.

3. **Deduplicate on full conversation content, not just the first messages.** Agentic sessions from the same project typically share an identical, often huge, system prompt (repo instructions, tool schemas). Hashing only the first 1-2 messages collapses genuinely different sessions into one.

4. **Don't hard-filter by character count.** Real system prompts can run tens of thousands of characters before any actual dialogue starts. Let the tokenizer's `truncation=True` handle length limits; keep a character cap only as a sanity check against corrupted records (e.g. >400k chars), not as a working filter.

5. **Basic secret redaction (API keys, emails, passwords) is table stakes — it is not sufficient for third-party data.** If your calibration corpus includes traffic from other people's projects rather than your own, treat this as a separate privacy/consent question before collecting anything.

**Before stratifying by length, print the actual token-count percentiles (p10/p50/p90/max)** across your collected sessions — don't guess bucket thresholds, derive them from the real distribution.

**Target sample count:** 256–512 sessions of 2048–4096+ tokens is a reasonable industry default. Fewer than ~100 makes the calibration statistically shaky.

---

## Step 3 — Calibration script

### 3.1 Load with the correct model class

```python
from transformers import AutoModelForMultimodalLM   # NOT AutoModelForCausalLM
```

`AutoModelForCausalLM` resolves to the text-only class mapping and silently drops `vision_config` / the nested `text_config` wrapper. The resulting checkpoint ends up architecturally incompatible with your production checkpoint (`AttributeError: ... has no attribute 'vision_config'` when you try to serve it).

**Before running a multi-hour calibration, verify the architecture actually matches:**

```bash
python3 -c "import json; print(json.load(open('/models/<bf16-repo>/config.json'))['architectures'])"
python3 -c "import json; print(json.load(open('/models/<fp8-repo>/config.json'))['architectures'])"
```

If these don't match, you're calibrating from the wrong base checkpoint — stop and find the correct one before proceeding.

### 3.2 Flatten nested config attributes in memory

```python
if hasattr(model.config, "text_config"):
    for attr in ("num_attention_heads", "num_key_value_heads", "hidden_size", "head_dim"):
        if hasattr(model.config.text_config, attr):
            setattr(model.config, attr, getattr(model.config.text_config, attr))
```

Multimodal wrapper configs keep these attributes nested under `text_config`. Some `llm-compressor` code paths read them from the top level directly — without this, you'll hit `ValueError: Cannot determine num_attention_heads from config`. This only touches the in-memory object, not the file on disk.

### 3.3 Recipe — use dynamic activation quantization

```yaml
quant_stage:
  quant_modifiers:
    QuantizationModifier:
      ignore: ["lm_head", "model.embed_tokens", "re:.*visual.*", "re:.*vision.*"]
      config_groups:
        group_0:
          weights:
            num_bits: 8
            type: float
            strategy: tensor
            dynamic: false
            symmetric: true
          input_activations:
            num_bits: 8
            type: float
            strategy: tensor
            dynamic: true      # match the vendor's own scheme — see rationale below
            symmetric: true
          targets: ["Linear"]
      kv_cache_scheme:
        num_bits: 8
        type: float
        strategy: tensor
        dynamic: false
        symmetric: true
```

**Why `dynamic: true` for activations:** check the reference checkpoint's own `quantization_config` — it very likely uses `"activation_scheme": "dynamic"`. Dynamic activation quantization recomputes the scale at runtime for every forward pass, based on the actual values in that specific request. This removes domain-representativeness as a risk factor entirely for activations: your calibration dataset's coverage no longer matters for this part, because nothing is frozen ahead of time. The only thing that genuinely needs a representative calibration corpus is the **KV-cache scale** (static, since it's baked into the checkpoint) — so that's the one place where dataset quality and diversity actually matter.

RMSNorm layers don't need explicit `ignore` entries — `targets: ["Linear"]` never matches them structurally.

### 3.4 Filter out sessions with no user message

```python
ds = ds.filter(lambda ex: any(m.get("role") == "user" for m in ex["messages"]))
```

Otherwise `apply_chat_template` throws `jinja2.exceptions.TemplateError: No user query found in messages` partway through processing.

### 3.5 Memory

`llm-compressor` defaults to sequential onloading (`device_map=None`, weights live on CPU, one layer at a time moves to GPU). With a 27B bf16 model that's ~54.6 GB of system RAM — tight on a 64 GB host, especially with other services running. Stop non-essential services during the calibration run.

---

## Step 4 — Reassemble config.json

Don't patch individual fields into the calibrated output's `config.json`. If your calibration accidentally ran with the wrong model class (Step 3.1), the resulting config's structure will genuinely differ from production — patching one missing key just produces a broken hybrid, and you'll hit a new structural error a few keys later.

**Verify `architectures` matches first.** If it does, take the reference checkpoint's full config structure, and overlay only the `quantization_config` produced by your calibration run:

```python
merged = dict(reference_config)
merged["quantization_config"] = calibrated_config["quantization_config"]
```

---

## Step 5 — MTP: verify before you trust it

If the base model ships an MTP module, don't assume calibration reached it. MTP predicts an *additional* future token and is typically only exercised in a dedicated speculative-decoding code path — a standard `forward()` call during calibration may never touch it.

**Verify with forward hooks before trusting the result:**

```python
mtp_call_counts = {}
for name, module in model.named_modules():
    if "mtp" in name.lower() and len(list(module.children())) == 0:
        module.register_forward_hook(
            lambda m, i, o, n=name: mtp_call_counts.update({n: mtp_call_counts.get(n, 0) + 1})
        )
# ... run oneshot() ...
if not mtp_call_counts:
    print("WARNING: MTP was never touched during calibration — its weights were quantized blind.")
```

If the count is zero (likely), don't ship blindly-quantized MTP weights. Two options:

- **Simplest and safest:** exclude MTP entirely from the recipe (`ignore` pattern matching `mtp.*`), keeping it in bf16. The memory cost is negligible (~400 MB for a single extra layer on a 27B model); the cost of a broken draft head is a complete loss of speculative decoding throughput.
- **Matching the vendor exactly:** inspect the reference checkpoint's actual `quantization_config.modules_to_not_convert` — the vendor may already quantize MTP's large projection matrices (attention/MLP) while keeping norms and small gates in bf16, possibly using a block-wise FP8 scheme (`weight_block_size`) rather than per-tensor. If you want bit-for-bit parity with their MTP quality, transplant their original MTP tensors directly instead of recalibrating:
  - If the block size and scheme match your target format, tensors can be dequantized back to bf16 and inserted as plain (unquantized) weights, matching an `ignore` entry for those modules.
  - Dequantization: `bf16_weight = fp8_weight.float() * scale.repeat_interleave(block_size, dim=0)[:rows].repeat_interleave(block_size, dim=1)[:, :cols]` — **watch the slicing**, `[:cols]` without an explicit axis slices dimension 0, not the last dimension; use `[:, :cols]`.
  - Verify the scale tensor's orientation matches the weight tensor's own (rows, cols) — some checkpoints store it transposed relative to what you'd expect from the weight's own shape. Detect and transpose rather than assuming.
  - After transplanting, always sanity-check `min/max/mean/has_nan` on the dequantized tensors — matching shapes doesn't guarantee correct values.
  - If the source checkpoint saved as a single non-sharded `model.safetensors` with no `model.safetensors.index.json`, you'll need to build the index from scratch (`safe_open(...).keys()` to enumerate existing tensors without loading data) before adding your new shard.
  - **Critical:** after replacing quantized tensors with plain bf16 ones, update `quantization_config.ignore` to include those exact module paths. Otherwise vLLM still expects a paired scale tensor for a module that's now plain bf16, and will fail to load or misinterpret the weights.

---

## Step 6 — Validate

Start vLLM against the new checkpoint and check the load log for a clean pass:

```
Resolved architecture: Qwen3_5ForConditionalGeneration
Resolved architecture: Qwen3_5MTP
Detected MTP model. Sharing target model embedding weights with the draft model.
Loading weights took 0.29 seconds
```

No missing-key or shape-mismatch errors means the structural work is done. Then validate on real traffic:

- **KV-cache calibration quality**: compare output quality/consistency on your agentic task suite against the pre-calibration checkpoint (`scale=1.0` baseline) and, if feasible, against an alternative inference stack running the same model at similar precision.
- **MTP acceptance rate**: check `/metrics` for `vllm:spec_decode_num_accepted_tokens_total` vs `vllm:spec_decode_num_draft_tokens_total`, or watch for periodic `SpecDecoding metrics` log lines during generation.

---

## Checklist

1. [ ] Build an isolated `llm-compressor` Docker image on top of your production vLLM image — don't touch the production tag.
2. [ ] Collect a calibration dataset from real traffic: session-event boundaries (not per-turn), full-content dedup hash, no hard character filter, length-distribution diagnostics before stratifying. Target 256–512 samples.
3. [ ] Load via `AutoModelForMultimodalLM` (or whatever multimodal-aware auto class your model card specifies) if the base model has a vision encoder — verify `architectures` matches production before running calibration, not after.
4. [ ] Flatten `text_config` attributes onto the top-level config object in memory before `oneshot()`.
5. [ ] Recipe: `targets: ["Linear"]`, `dynamic: true` for activations (match the vendor's scheme unless you have a specific reason not to), sensible `ignore` list for vision/lm_head/embeddings.
6. [ ] Filter out sessions with no `role="user"` message before tokenization.
7. [ ] Verify with forward hooks whether MTP is actually reached during calibration. If not, exclude it from quantization or transplant the vendor's original weights with proper dequantization — don't ship blindly-quantized MTP weights.
8. [ ] Rebuild `config.json` by taking the reference checkpoint's structure wholesale plus your calibration's `quantization_config` — don't patch individual fields.
9. [ ] Sync `quantization_config.ignore` with whatever tensors you manually modified (e.g. transplanted MTP weights).
10. [ ] Validate: clean vLLM startup → real traffic → MTP acceptance rate → task-quality comparison against the pre-calibration baseline.

---

## Key takeaway

Most of the effort here isn't the calibration run itself (it finishes in minutes) — it's reconciling a general-purpose tool's assumptions (`llm-compressor`) against the specifics of a particular hybrid, multimodal architecture with an MTP draft head. Every mismatch was best resolved by checking the actual reference checkpoint's config and tensor shapes directly, rather than assuming "how this usually works."