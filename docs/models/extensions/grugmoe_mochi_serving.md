# Serving Mochi (GrugMoE 535B-A23B) on 4xB200

This page gives the recipe we used to serve Marin's Mochi checkpoints on one 4xB200 node. Every option below is off by
default. The measurements behind each one, and the alternatives that did not help, are in
[marin-community/marin#12482](https://github.com/marin-community/marin/issues/12482).

We measured on B200 (sm_100), with these options as an out-of-tree plugin on this fork at 36cef9c0. The in-tree options
are a port of that plugin. On one 4xB200 node, on Marin's released SFT, they matched it: served BPB within 0.00013 per
set, sampling A/B passing, and throughput within 1%. GB200 has the same sm_100 architecture but has not been tested.

## The recipe on this fork

One replica is TP1 x DP4 x EP4 on four GPUs and serves about 208 concurrent agent sessions.

```bash
vllm serve "$MOCHI_CHECKPOINT" \
  --tensor-parallel-size 1 --data-parallel-size 4 --enable-expert-parallel \
  --all2all-backend flashinfer_nvlink_one_sided \
  --quantization online \
  --quantization-config '{"moe": {"weight": "nvfp4", "weight_scale_rule": "4over6_mse", "activation": "nvfp4_static_global"}}' \
  --no-enable-flashinfer-autotune \
  --kv-cache-dtype fp8 --enable-prefix-caching \
  --kv-offloading-size 160 --kv-offloading-backend native \
  --gpu-memory-utilization 0.93 --max-model-len 132000 \
  --max-num-batched-tokens 2048 --max-num-seqs 64 \
  --compilation-config '{"cudagraph_mode": "FULL_AND_PIECEWISE", "splitting_ops": ["vllm::unified_attention_with_output", "vllm::unified_mla_attention_with_output", "vllm::mamba_mixer2", "vllm::mamba_mixer", "vllm::short_conv", "vllm::linear_attention", "vllm::unified_kv_cache_update", "vllm::unified_mla_kv_cache_update", "vllm::grug_moe_short_conv"]}' \
  --additional-config '{"grugmoe": {"global_kv_native": true, "fuse_dense": true, "router_bf16": true, "fuse_route": true, "fuse_sconv": true, "match_xsa_v": true, "kv_scales": {"path": "examples/grugmoe/kv_scales_mochi_sft_fullab_v2_step_400407.json", "sha256": "726cb3dd912e90ee95d8e2aeeb9e39e2146fd2412186962591a720e7c551d5e1"}}}' \
  --reasoning-parser grug --enable-auto-tool-choice --tool-call-parser hermes
```

What each piece does:

- **`grugmoe` options.**
  - `global_kv_native` stores the global layers' six logical KV heads instead of twelve repeated ones. That gives +54% KV tokens per GPU, and the math is the same.
  - `fuse_dense` and `router_bf16` cut the dense GEMMs per layer. The BF16 router dot is the trainer's own dot.
  - `fuse_route` and `fuse_sconv` fuse the QB router into one kernel and skip the ShortConv decode copy. Exact top-k ties go to the lowest expert index.
- **Calibrated FP8 KV.** `kv_scales` and `match_xsa_v` make FP8 KV usable on Mochi. Plain FP8 KV raises BPB by about 1.9: XSA projects off the current token's value, and rounding V in one global layer alone adds 2.4. The sha256 puts the scale file's contents into the compile hash.
- **NVFP4 routed experts.**
  - `weight_scale_rule: 4over6_mse` picks each 16-weight block's scale by reconstruction error.
  - `nvfp4_static_global` activations let the expert-parallel modular TRTLLM path start.
  - `--quantization online` with an explicit `moe` spec quantizes only the routed experts; attention, latent and shared experts stay BF16.
- **`--max-num-batched-tokens 2048`.** At 8,192 the profiling run reserves activation memory the KV pool then lacks. 2,048 gave a 29% larger pool.
- **`splitting_ops`.** It must list `vllm::grug_moe_short_conv`, or the fork forces cudagraph mode NONE.
- **The CPU tier.** At 160 GiB per DP rank the host needs 4 x 160 GiB of pinned memory plus ~31 GiB of engine RSS.
  - The companion cache and routing PR adds `--kv-offloading-memory memfd` for when `/dev/shm` is smaller than that.
  - It also adds `--mamba-keep-prompt-end`, `--keep-sliding-window-prompt-end`, `--keep-reply-end` and `--data-parallel-session-affinity`. Our measured recipe used all of them; the command above is the part this PR provides.
  - Without the session affinity option, pin each agent session to one DP rank from the client with `X-data-parallel-rank`, choosing the least-loaded rank when the session starts.
- **Parsers.** `grug` and `hermes` are the fork's parsers for Marin's chat format; our measured runs used an equivalent out-of-tree parser for the same format. Send `chat_template_kwargs: {"enable_thinking": true}` for thinking mode.

On this fork the NVFP4 experts run through the modular TRTLLM kernel. With that kernel, on our own SFT of the same base,
the worst of nine held-out sets was +0.0034 BPB against the trainer (mean +0.0022). The DeepGEMM
MegaMoE kernel below kept all nine within the guide, at a worst set of +0.0026. On Marin's released SFT, our gate (MegaMoE
experts and calibrated FP8 KV against a served MXFP8 / BF16-KV reference) gave +0.00057 mean ΔBPB, all nine sets within
0.003.

## After a refresh past upstream 819852df and 8f3c672dc

Two pieces of our measured recipe are upstream vLLM code that this fork does not have yet. We left them out of the fork
rather than backport them; they become available once a refresh brings them in.

- **GPU prompt lookup on the V2 model runner** (vllm-project/vllm 819852df, PR 40704).
  - It gave +27.9% generated tok/s per B200 on paired runs, with ~1.8-2.0 tokens per verification step.
  - Set it once the fork has the commit:
    ```bash
    --speculative-config '{"method": "ngram_gpu", "num_speculative_tokens": 3, "prompt_lookup_min": 2, "prompt_lookup_max": 4, "rejection_sample_method": "standard"}'
    ```
- **DeepGEMM NVFP4 MegaMoE** (upstream vLLM 4d58fa254a86, vllm-project/vllm#61538). It is pinned to vllm-project/DeepGEMM `e84cd4fb` (2.8.1) at upstream `8f3c672dc`.
  - Against the modular NVFP4 path on the same boards and our fork:
    - +0.2 and +0.4% without lookup;
    - −0.9 to +9.4% with lookup;
    - +17.7% without lookup on a vLLM 0.34 dev build.
  - Numerics were better: mean served ΔBPB +0.0014 against +0.0022, worst set +0.0026 against +0.0034.
  - GrugMoE also needs a small hand-off from its routing to the MegaMoE runner: about 280 lines plus a few in the MoE runner. We have it ported and can send it once the refresh lands.
  - In config form the hand-off would hang off `--moe-backend deep_gemm_mega_moe`, the backend name this fork already uses for DeepSeek-V4. The static activation key should then be unnecessary, since that kernel scales each dispatched token itself; `weight_scale_rule` stays.

A fused MTP head served as a V2 speculator gave a further +26.4% over prompt lookup. Its weights were trained on outputs
of a private SFT and are not published. The drafter and its checkpoint format are in
[GrugMoE fused MTP head](../../features/speculative_decoding/grugmoe_mtp.md); the trainer is a companion PR to
marin-community/marin.

## Calibrating the FP8 KV scales

Calibrate once per checkpoint:

1. Serve with a BF16 KV cache (`--kv-cache-dtype auto`), `--enforce-eager` and
   `--additional-config '{"grugmoe": {"kv_stats_dir": "<dir>"}}'`, and send a representative workload. We used nine
   held-out sets of agentic and science traces.
2. Run `python tools/grugmoe_kv_scales.py --expect-ranks 4 <dir>/kvstats.*.json > kv_scales.json`.
3. Serve with `--kv-cache-dtype fp8` and the `kv_scales` path and `sha256sum` of the file, plus `match_xsa_v`.

`examples/grugmoe/kv_scales_mochi_sft_fullab_v2_step_400407.json` holds the scales for Marin's released SFT
(`open-athena/Marin-Mochi-535B-A23B`, branch `sft-fullab-v2-step-400407`).

## Checking a deployment

These are the gates every option above passed:
- served BPB (`prompt_logprobs`) on held-out traces against the trainer or a BF16-KV served reference, with 0.003 per set as a guide;
- same-target sampling A/A over 128 prompts x 32 samples;
- both EOS ids (128001, 128009);
- a real tool-call round trip.

`prompt_logprobs` bypass the prefix cache. Check cache-retention options on real next turns instead, against an engine
started with `--no-enable-prefix-caching`.
