# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused GrugMoE decode kernels (the fuse_route serving lever).

torch.ops.vllm.grug_moe_route(router_logits fp32 [M, E], bias fp32 [E],
padding bool [M] | None, top_k, weight_sum, eps)
    -> (weights fp32 [M, top_k], ids int32 [M, top_k])

The Grug QB router (GrugMoeRouter._compute_routing) in one kernel: padded
rows' logits read as 0; top-k of logits + bias, descending; sigmoid of the
raw logits at the selected experts, scaled to weight_sum / (sum + eps); padded
rows' weights 0. The stock path runs about ten kernels per layer (masked
fills, add, top-k gather and sort, slice, gather, sigmoid, sum, scale, cast).

Exact ties at the top-k cutoff go to the lowest expert index (an argmax
scan). torch.topk may pick any of the tied experts, so the two can select
different, equally scored experts there.
"""

import torch

from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

# One program holds a row's logits in registers.
GRUG_ROUTE_MAX_EXPERTS = 1024


def grug_moe_route_reference(
    router_logits: torch.Tensor,
    bias: torch.Tensor,
    padding: torch.Tensor | None,
    top_k: int,
    weight_sum: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The fused kernel's semantics in torch, ties to the lowest index."""
    logits = router_logits.float()
    if padding is not None:
        logits = logits.masked_fill(padding[:, None], 0)
    # A stable descending sort keeps tied experts in index order.
    selected = torch.sort(logits + bias.float(), dim=-1, descending=True, stable=True)
    selected = selected.indices[:, :top_k]
    weights = torch.sigmoid(torch.gather(logits, -1, selected))
    weights = weights * (weight_sum / (weights.sum(-1, keepdim=True) + eps))
    if padding is not None:
        weights = weights.masked_fill(padding[:, None], 0)
    return weights, selected.to(torch.int32)


@triton.jit
def _grug_moe_route_kernel(
    logits_ptr,
    bias_ptr,
    padding_ptr,
    weights_ptr,
    ids_ptr,
    stride_logits,
    weight_sum,
    eps,
    E: tl.constexpr,
    BLOCK_E: tl.constexpr,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_PADDING: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_E)
    valid = offs < E
    logits = tl.load(logits_ptr + row * stride_logits + offs, mask=valid, other=0.0).to(
        tl.float32
    )
    if HAS_PADDING:
        padded = tl.load(padding_ptr + row) != 0
        logits = tl.where(padded, 0.0, logits)
    bias = tl.load(bias_ptr + offs, mask=valid, other=0.0)
    score = tl.where(valid, logits + bias, float("-inf"))
    kk = tl.arange(0, BLOCK_K)
    weights = tl.zeros([BLOCK_K], dtype=tl.float32)
    ids = tl.zeros([BLOCK_K], dtype=tl.int32)
    for j in tl.static_range(K):
        # argmax returns the first (lowest) index of the maximum.
        idx = tl.argmax(score, 0)
        w = tl.sigmoid(tl.sum(tl.where(offs == idx, logits, 0.0), 0))
        weights = tl.where(kk == j, w, weights)
        ids = tl.where(kk == j, idx.to(tl.int32), ids)
        score = tl.where(offs == idx, float("-inf"), score)
    scale = weight_sum / (tl.sum(weights, 0) + eps)
    if HAS_PADDING:
        scale = tl.where(padded, 0.0, scale)
    mask = kk < K
    tl.store(weights_ptr + row * K + kk, weights * scale, mask=mask)
    tl.store(ids_ptr + row * K + kk, ids, mask=mask)


def grug_moe_route(
    router_logits: torch.Tensor,
    bias: torch.Tensor,
    padding: torch.Tensor | None,
    top_k: int,
    weight_sum: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not HAS_TRITON or not router_logits.is_cuda:
        return grug_moe_route_reference(
            router_logits, bias, padding, top_k, weight_sum, eps
        )
    num_rows, num_experts = router_logits.shape
    if num_experts > GRUG_ROUTE_MAX_EXPERTS:
        raise ValueError(
            f"grug_moe_route supports at most {GRUG_ROUTE_MAX_EXPERTS} experts"
        )
    weights = torch.empty(
        num_rows, top_k, dtype=torch.float32, device=router_logits.device
    )
    ids = torch.empty(num_rows, top_k, dtype=torch.int32, device=router_logits.device)
    if num_rows:
        logits = router_logits
        if logits.stride(-1) != 1:
            logits = logits.contiguous()
        _grug_moe_route_kernel[(num_rows,)](
            logits,
            bias.float().contiguous(),
            padding if padding is not None else logits,
            weights,
            ids,
            logits.stride(0),
            float(weight_sum),
            float(eps),
            E=num_experts,
            BLOCK_E=triton.next_power_of_2(num_experts),
            K=top_k,
            BLOCK_K=triton.next_power_of_2(top_k),
            HAS_PADDING=padding is not None,
            num_warps=4,
        )
    return weights, ids


def _grug_moe_route_fake(
    router_logits: torch.Tensor,
    bias: torch.Tensor,
    padding: torch.Tensor | None,
    top_k: int,
    weight_sum: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_rows = router_logits.shape[0]
    return (
        router_logits.new_empty(num_rows, top_k, dtype=torch.float32),
        router_logits.new_empty(num_rows, top_k, dtype=torch.int32),
    )


direct_register_custom_op(
    op_name="grug_moe_route",
    op_func=grug_moe_route,
    fake_impl=_grug_moe_route_fake,
)
