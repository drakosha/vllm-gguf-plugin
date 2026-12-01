# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Padding rows routed to expert -1 must not read weights or add output.

vLLM marks padding rows with id -1, and CUDA graph capture pads every row
(vllm-gguf-plugin#163). Adapted from the test in vllm-gguf-plugin#130.
"""

import pytest
import torch
from gguf import GGMLQuantizationType, quantize

from vllm_gguf_plugin.quantization.fused_moe import _fused_moe_gguf

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

_Q8_0 = int(GGMLQuantizationType.Q8_0)
_EXPERTS, _HIDDEN, _INTERMEDIATE, _TOP_K = 4, 256, 256, 2


def _experts(rows: int, cols: int) -> torch.Tensor:
    values = torch.randn(_EXPERTS, rows, cols).numpy()
    return torch.from_numpy(quantize(values, GGMLQuantizationType.Q8_0)).cuda()


# 16 tokens take the MMVQ path, 128 the MMQ path.
@pytest.mark.parametrize("num_tokens", [16, 128])
@torch.inference_mode()
def test_negative_expert_ids_contribute_nothing(num_tokens: int):
    torch.manual_seed(0)
    w13 = _experts(2 * _INTERMEDIATE, _HIDDEN)
    w2 = _experts(_HIDDEN, _INTERMEDIATE)
    x = torch.randn(num_tokens, _HIDDEN, dtype=torch.bfloat16, device="cuda")
    ids = torch.randint(
        0, _EXPERTS, (num_tokens, _TOP_K), dtype=torch.int32, device="cuda"
    )
    weights = torch.rand(num_tokens, _TOP_K, dtype=torch.float32, device="cuda")

    padded = slice(num_tokens // 2, None)
    padded_ids = ids.clone()
    padded_ids[padded] = -1
    padded_ids[0, 1] = -1  # a single empty slot of a real token
    out = _fused_moe_gguf(x, w13, w2, weights, padded_ids, _Q8_0, _Q8_0, "silu")
    torch.cuda.synchronize()

    ref_weights = weights.clone()
    ref_weights[0, 1] = 0
    ref = _fused_moe_gguf(x, w13, w2, ref_weights, ids, _Q8_0, _Q8_0, "silu")

    assert torch.count_nonzero(out[padded]) == 0
    torch.testing.assert_close(out[: num_tokens // 2], ref[: num_tokens // 2])
    # The captured graph replays the caller's routing tensors.
    assert bool((padded_ids[padded] == -1).all())
