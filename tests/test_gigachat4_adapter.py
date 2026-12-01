# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import gguf
import torch

from vllm_gguf_plugin.weights_adapter import gigachat4
from vllm_gguf_plugin.weights_adapter.gigachat4 import GigaChat4GGUFAdapter


def _adapter(monkeypatch, tensor_names: list[str]) -> GigaChat4GGUFAdapter:
    monkeypatch.setattr(gigachat4, "get_gguf_tensor_names", lambda _: tensor_names)
    text_config = SimpleNamespace(
        model_type="gigachat4", full_attention_layers=[0], num_hidden_layers=2
    )
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(get_text_config=lambda: text_config)
    )
    adapter = GigaChat4GGUFAdapter()
    adapter.build_name_map(SimpleNamespace(backbone=()), model_config)
    return adapter


def test_gigachat4_restores_kv_b_proj_from_llama_cpp_split(monkeypatch):
    """Undo the DeepSeek converter's per-head K/V split, quantized K included."""
    num_heads, nope_dim, v_dim, kv_lora_rank = 2, 32, 16, 32
    kv_b = torch.randn(num_heads * (nope_dim + v_dim), kv_lora_rank)

    # convert_hf_to_gguf: split per head, store K transposed.
    k_b, v_b = kv_b.view(num_heads, nope_dim + v_dim, -1).split([nope_dim, v_dim], 1)
    k_b = k_b.transpose(1, 2).contiguous()
    k_b_q8 = gguf.quants.quantize(k_b.numpy(), gguf.GGMLQuantizationType.Q8_0)
    k_b_decoded = torch.from_numpy(
        gguf.quants.dequantize(k_b_q8, gguf.GGMLQuantizationType.Q8_0)
    )

    adapter = _adapter(monkeypatch, ["blk.0.attn_k_b.weight", "blk.0.attn_v_b.weight"])
    q8_type = torch.tensor(gguf.GGMLQuantizationType.Q8_0)
    loaded = list(
        adapter.transform_weights(
            [
                ("blk.0.attn_k_b.weight_type", q8_type),
                ("blk.0.attn_k_b.weight", torch.from_numpy(k_b_q8)),
                ("blk.0.attn_v_b.weight", v_b.contiguous()),
            ],
            model_config=None,
        )
    )

    expected = torch.cat([k_b_decoded.transpose(1, 2), v_b], dim=1).flatten(0, 1)
    assert [name for name, _ in loaded] == ["model.layers.0.self_attn.kv_b_proj.weight"]
    assert torch.equal(loaded[0][1], expected)
    assert "model.layers.0.self_attn.kv_b_proj" in adapter.extra_unquantized_modules


def test_gigachat4_inverts_converter_gdn_transforms(monkeypatch):
    """The converter stores -exp(A_log) and squeezes the conv kernel."""
    a_log = torch.randn(4)
    conv = torch.randn(8, 1, 4)

    adapter = _adapter(monkeypatch, ["blk.1.ssm_a", "blk.1.ssm_conv1d.weight"])
    loaded = dict(
        adapter.transform_weights(
            [
                ("blk.1.ssm_a", -torch.exp(a_log)),
                ("blk.1.ssm_conv1d.weight", conv.squeeze()),
            ],
            model_config=None,
        )
    )

    torch.testing.assert_close(loaded["model.layers.1.self_attn.A_log"], a_log)
    assert torch.equal(loaded["model.layers.1.self_attn.conv1d.weight"], conv)
