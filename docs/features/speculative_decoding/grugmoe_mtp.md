# GrugMoE fused MTP head

GrugMoE checkpoints have no multi-token-prediction (MTP) layers from pretraining.
This drafter serves a separately trained, DeepSeek-style MTP head inside the
target's step on the V2 model runner, with the target's GPUs, expert-parallel
layout and CUDA graphs. It is opt-in: nothing changes unless the speculative
config points at a head checkpoint.

No head checkpoint is published. The heads we served were trained on outputs of
one of our own SFTs. The trainer is a companion PR to marin-community/marin;
any trainer that writes the [checkpoint format](#checkpoint-format) below can
produce a head.

## The head

One dense block that reuses the target's embedding, final norms
(`model.norm` and `model.final_gated_norm`) and LM head:

```text
u   = w_in [e_norm(embed(x_{t+1})); h_norm(h_t)]       h_t: target final hidden (depth 1), else the previous depth's y
a   = a_norm(u)
u  += o_proj(2 sigmoid(gate(a)) * Attn(q_gain * rope(rms(q_proj(a))), K_L, V_L))
m   = m_norm(u)
u  += down(silu(g) * up),  [g; up] = gate_up(m)
y   = final_gated_norm(norm(u))  ->  logits = lm_head(y)  ->  x_{t+k+1}
```

The attention is query-only over the KV cache of one target layer `L`
(`kv_layer`, a sliding-window layer; 46 for the 48-layer Mochi), through
vLLM's cross-layer KV sharing, the path Gemma 4 MTP uses. The head writes no KV,
so a sequence costs no extra KV, and every draft depth keeps its query at the
last verified position (`advance_draft_positions` is False). `rms` is GrugMoE's
parameter-free RMS norm and `rope` is the target's half RoPE with interleaved
pairs. At load the speculator checks the target layer's sliding window, KV
heads, RoPE and KV cache dtype against the head.

The head's attention layer is named `grugmoe_mtp.layers.48.attn`. vLLM orders
KV caches by the layer index in each attention layer's name, and
`ATTN_LAYER_INDEX = 48` sorts the head after Mochi's 48 decoder layers. It
assumes the target's layer count: for a target with more layers, the index
must be raised past the target's last layer.

## Serving

```bash
vllm serve <grugmoe-checkpoint> \
    --speculative-config '{"method": "mtp", "model": "<head-dir>",
      "num_speculative_tokens": 3, "draft_sample_method": "greedy",
      "rejection_sample_method": "standard", "disable_eagle_block_drop": true}'
```

The head runs on the V2 model runner only; the V1 runner refuses it.

Set `disable_eagle_block_drop`. vLLM treats `mtp` as an EAGLE-like method and,
on each prefix hit, drops the trailing block of the KV cache groups that hold
the drafter's KV, because an EAGLE drafter writes KV for a lookahead token past
the hit. This head writes no KV and owns no KV cache group, so the drop falls
back to every group: each hit loses its last block of target KV and, on Mochi,
its ShortConv state checkpoint. With the drop on, the head lost prefix hits and
served 14% less. The speculator logs a warning while it is on. With it off, the
scheduler logs that disabling the drop is experimental; for this head that is
expected.

Add `"quantization": "fp8"` to the speculative config to draft in FP8: the
head's projections (`w_in`, `q_proj`, `o_proj`, `gate_up`, `down`) and a
drafting copy of the target's LM head use per-output-channel FP8 E4M3 weights
with per-token activation scales (cutlass `scaled_mm`). Verification keeps the
target's LM head, so served tokens are unchanged; only the drafts can change.
FP8 drafting needs the whole LM head on each rank (no tensor-parallel vocab
shards), no logit soft cap or scale, and logits in the LM head's dtype; other
values of `quantization` are refused. The FP8 copy of the LM head is built once
at load, so after a target weight reload it drafts with the old head until the
engine restarts; BF16 drafting shares the target's head and has no such lag.

### With an FP8 KV cache

The head reads layer `L`'s cache in place, so it runs with that layer's cache
dtype and K/V scales. With `--kv-cache-dtype fp8` and the `grugmoe` `kv_scales`
option (see [Serving Mochi](../../models/extensions/grugmoe_mochi_serving.md)),
the speculator copies layer `L`'s calibrated K and V scales onto the head's
attention after the target has loaded. The calibration file names target layers
only: `kv_scales` applies to GrugMoE's own attention layers and never needs an
entry for the head's layer (`grugmoe_mtp.layers.48.attn`). The head's query
scale is its own `q_scale` when the backend takes FP8 queries, and 1.0
otherwise. As for the target, FlashInfer with BF16 queries and non-unit K/V
scales is refused. `match_xsa_v` changes only the target's XSA; the head has no
XSA. Like the FP8 LM-head copy, the head's K/V scales are copied once at load,
so if a target weight reload changes layer `L`'s scales, the head's are stale
until the engine restarts.

## Checkpoint format

A head directory holds `config.json` and `model.safetensors`.

`config.json` (`GrugMoeMTPConfig`):

| key | value |
|---|---|
| `model_type` | `"grug_moe_mtp"` |
| `architectures` | `["GrugMoeMTPModel"]` |
| `hidden_size` | target hidden size `D` |
| `num_attention_heads` | query heads `H` |
| `num_key_value_heads` | KV heads of layer `L` |
| `head_dim` | `hd` |
| `intermediate_size` | MLP width `F` |
| `sliding_window` | layer `L`'s window |
| `kv_layer` | `L` |
| `rope_theta`, `rope_fused`, `max_position_embeddings` | the target's RoPE; `max_position_embeddings` must cover `max_model_len` |
| `rms_norm_eps` | eps of the head's RMSNorm weights |
| `vocab_size` | the target's vocabulary |
| `q_scale` | FP8 query scale, used only when layer `L` has an FP8 cache and the backend quantizes the query: the next power of two >= 1.5 * max\|q\| / 448 |
| `num_hidden_layers`, `num_nextn_predict_layers` | 1 |
| `tie_word_embeddings` | false |
| `torch_dtype` | `"bfloat16"` |

`model.safetensors` holds BF16 weights in torch `[out, in]` layout, except
`q_gain`, which is F32. Names have no `model.` prefix:

| name | shape |
|---|---|
| `e_norm.weight`, `h_norm.weight`, `a_norm.weight`, `m_norm.weight` | `[D]` |
| `w_in.weight` | `[D, 2D]` (input: embedding half first, hidden half second) |
| `q_proj.weight` | `[H * hd, D]` |
| `q_gain` | `[H]` |
| `gate.weight` | `[H, D]` |
| `o_proj.weight` | `[D, H * hd]` |
| `gate_up.weight` | `[2F, D]` (gate rows first, then up) |
| `down.weight` | `[D, F]` |

The loader refuses unknown and missing names. For Mochi (`D` 6144, `H` 48,
`hd` 128, 12 KV heads, `F` 12288) the head has ~377M parameters, ~0.75 GB in
BF16 per rank.

## Training

The heads were trained online against a frozen GrugMoE SFT (no hidden states
are stored): per depth `k`, KL(p_target(x_{t+k+1}) || q_k) at temperature 1
with teacher-forced inputs, depth weights 1 / 0.7 / 0.5, on positions whose
predicted token is an assistant token, with the head attending over the
target's own frozen layer-`L` K/V under the target's sliding-window mask for
every depth.

## Measured

All numbers are from Mochi on B200, with the head served by an out-of-tree
plugin on this fork at 36cef9c0 plus a backport of upstream GPU prompt lookup
for the V2 runner. In a 4xB200 check on the same boards (one of our SFTs and its
head, modular NVFP4 experts, FP8 drafting, 208 agents, one 300 s window), this
in-tree port served 1,668.7 generated tok/s per B200 at 2.166 tokens per
verification step, against 1,665.7 and 2.161 for the plugin. The full record is in
[marin-community/marin#12482](https://github.com/marin-community/marin/issues/12482).

The head was trained online on 300M tokens against one LoRA SFT of Mochi
step-393491, merged to BF16. On held-out data of that SFT, offline, it gives
2.408 expected tokens per verification step at K = 3 with greedy drafts
(1 + sum over depths of the product of the per-depth acceptances), against
1.808 for GPU prompt lookup K3 (match 2-4) on the same positions. It transfers
to other SFTs of the same base without retraining: 2.390 and 2.375 on two of
them, and 2.407 and 2.404 on two checkpoints of another SFT of the same base,
which a fine-tune on each checkpoint lifted to 2.433 (60M tokens) and 2.428.

Served on 4xB200 (NVFP4 experts, 208 concurrent agents, reply-end keep on, a
600 s warmup then four paired 300 s windows on the same boards and workload),
with the head fine-tuned on the served checkpoint (2.433 offline):

| arm | generated tok/s per B200 | tokens per verification step |
|---|---|---|
| GPU prompt lookup K3 (`ngram_gpu`, match 2-4) | baseline | 1.50 |
| MTP head K3, BF16 drafting | +26.4% [+25.0, +27.9] over lookup | 2.14 |
| MTP head K3, FP8 drafting | +2.7% [+0.9, +4.5] over BF16 drafting (2 replicates, 8 windows) | 2.13 |
| MTP head K2 | -3.4% [-9.4, +2.7] vs K3 | 1.95 |
| MTP head K4 | -2.5% [-6.4, +1.5] vs K3 | 2.23 |

Gains are paired by window with 95% t-intervals. K3 is the draft length to use
at this load: K2 and K4 had lower point estimates, though both intervals
include zero. Each depth costs ~6% of a step, ~1.5% for the head and the rest for
verifying one more token per request, and the fourth depth adds only 0.09
tokens per step. Per-turn prefix-cache reuse matched lookup's. FP8 drafting
took the block from 143 to 90 us and the LM head from 267 to 125 us per depth
on one B200 at 46 rows, for ~0.4 GB more per rank. On an earlier run of the
same head (six paired 240 s windows, without the reply-end keep), a sampling
A/B of the MTP engine against an engine without drafts (128 prompts, 0.89M
tokens) gave a mean logprob difference of -0.0010, 95% CI [-0.0079, +0.0055],
KS D 0.003.

The lookup baseline needs GPU prompt lookup on the V2 runner, which this fork
gets with a refresh past upstream vllm-project/vllm 819852df; until then it
refuses `ngram_gpu` on V2.
