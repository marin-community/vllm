# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NVFP4 weight encoding with "4 over 6" block scales chosen by MSE.

Selected for online NVFP4 routed experts by ``weight_scale_rule="4over6_mse"``
on the MoE QuantSpec. Each 16-weight block gets two candidate E4M3 scales, one
that maps the block maximum to 6 (the stock encoding) and one that maps it to
4, and keeps the one with the lower squared reconstruction error. The packed
E2M1 values, the linear block-scale layout and the global scale keep the stock
formats, so every NVFP4 expert kernel consumes them unchanged.
"""

import torch

FLOAT8_E4M3_MAX = 448


def scaled_fp4_quant_4over6(
    weight: torch.Tensor,
    global_scale: torch.Tensor,
    is_sf_swizzled_layout: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """NVFP4-encode one expert weight with "4 over 6" block scales.

    Drop-in for ``scaled_fp4_quant(..., is_sf_swizzled_layout=False)`` on a
    contiguous BF16 ``(N, K)`` weight, using FlashInfer's CuTe-DSL
    linear-layout encoder with ``NVFP44Over6Config(err_mode="MSE")``.

    Returns:
        Packed E2M1 ``(N, K // 2)`` and E4M3 block scales ``(N, K // 16)``.
    """
    if is_sf_swizzled_layout:
        raise ValueError("4-over-6 NVFP4 weights use linear block scales")
    if weight.ndim != 2 or weight.dtype != torch.bfloat16 or weight.shape[1] % 16:
        raise ValueError(
            "4-over-6 NVFP4 weights need a 2D BF16 weight whose last dim is a "
            f"multiple of 16, got {tuple(weight.shape)} {weight.dtype}"
        )
    # FlashInfer is an optional dependency.
    try:
        from flashinfer.quantization.kernels import nvfp4_quantize as kernels
        from flashinfer.quantization.nvfp4_quantization_utils import (
            NVFP44Over6Config,
        )
    except ImportError as e:
        raise ImportError(
            "weight_scale_rule='4over6_mse' needs a FlashInfer build with the "
            "CuTe-DSL NVFP4 4-over-6 encoder (NVFP44Over6Config)"
        ) from e

    weight = weight.contiguous()
    rows, width = weight.shape
    groups = rows * (width // 16)
    launch, groups_per_block = kernels._get_compiled_kernel_nvfp4(
        "bfloat16",
        width,
        sf_layout=kernels.SF_LAYOUT_LINEAR,
        enable_pdl=False,
        disable_fp4_quant_fast_math=False,
        nvfp4_4over6_config=NVFP44Over6Config(
            e4m3_max=FLOAT8_E4M3_MAX, err_mode="MSE"
        ),
        global_scale_is_tensor=True,
    )
    num_blocks = min(
        (groups + groups_per_block - 1) // groups_per_block,
        kernels.get_num_sm(weight.device) * kernels._BLOCKS_PER_SM,
    )
    packed = torch.empty((rows, width // 2), device=weight.device, dtype=torch.uint8)
    scales = torch.empty(groups, device=weight.device, dtype=torch.uint8)
    launch(
        weight,
        packed,
        scales,
        rows,
        groups,
        num_blocks,
        global_scale.reshape(1).to(device=weight.device, dtype=torch.float32),
    )
    return packed, scales.view(torch.float8_e4m3fn).view(rows, width // 16)
