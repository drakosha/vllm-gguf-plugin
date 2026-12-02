# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from types import SimpleNamespace

import gguf
import pytest
import torch
from transformers import PretrainedConfig
from vllm.config import ParallelConfig
from vllm.config.load import LoadConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.models.registry import ModelRegistry

from vllm_gguf_plugin import register
from vllm_gguf_plugin.loader import GGUFModelLoader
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


def test_dense_gguf_modules_and_experts_use_model_precision(tmp_path):
    path = tmp_path / "tiny.gguf"
    writer = gguf.GGUFWriter(path, "gigachat4")
    out = torch.arange(32, dtype=torch.float16).reshape(4, 8)
    experts = torch.stack((out, -out))
    writer.add_tensor("blk.1.ssm_out.weight", out.numpy())
    writer.add_tensor("blk.1.ffn_up_exps.weight", experts.numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    config = PretrainedConfig()
    config.model_type = "gigachat4"
    config.full_attention_layers = [0]
    config.num_hidden_layers = 2
    model_config = SimpleNamespace(
        model_weights=str(path), hf_config=config, dtype=torch.bfloat16
    )
    loader = GGUFModelLoader(LoadConfig(load_format="gguf"))
    adapter, plan = loader._prepare_adapter(model_config)
    assert "model.layers.1.self_attn.out_proj" in plan.unquantized_modules
    weights = dict(loader._iter_weights(adapter, plan, model_config))
    for index, expected in enumerate(experts):
        name = f"model.layers.1.mlp.experts.{index}.up_proj.weight"
        torch.testing.assert_close(weights[name], expected.bfloat16())

    out_name = "model.layers.1.self_attn.out_proj.weight"
    loaded_out = weights[out_name]
    torch.testing.assert_close(loaded_out, out)
    assert not loaded_out.untyped_storage().resizable()
    # Mutating the private mapping must leave the weight file unchanged.
    loaded_out.zero_()
    reloaded_out = dict(loader._iter_weights(adapter, plan, model_config))[out_name]
    torch.testing.assert_close(reloaded_out, out)


@pytest.mark.skipif(
    "GigaChat4ForCausalLM" not in ModelRegistry.get_supported_archs(),
    reason="requires GigaChat4 support in vLLM",
)
def test_embedded_mtp_reads_target_config_and_uses_gguf_weights(tmp_path):
    register()
    hf_dir = tmp_path / "hf"
    hf_dir.mkdir()
    (hf_dir / "config.json").write_text(
        json.dumps(
            {"model_type": "gigachat4", "architectures": ["GigaChat4ForCausalLM"]}
        )
    )
    shard = tmp_path / "model.gguf"
    shard.touch()
    args = EngineArgs(
        model=str(shard),
        tokenizer=str(hf_dir),
        max_model_len=4096,
        dtype="bfloat16",
        speculative_config={"method": "mtp", "num_speculative_tokens": 1},
    )
    target = args.create_model_config()
    draft = args.create_speculative_config(target, ParallelConfig()).draft_model_config
    assert draft.architecture == "GigaChat4MTPModel"
    assert GigaChat4GGUFAdapter.architecture(draft.hf_config) == draft.architecture
    assert draft.model_weights == str(shard)
    assert draft.quantization == target.quantization == "gguf"
