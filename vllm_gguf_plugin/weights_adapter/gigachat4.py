# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from collections.abc import Iterable

import gguf
import torch

from ..gguf_files import GGUFModelFiles
from ..weight_utils import get_gguf_tensor_names, split_stacked_experts
from .base import BaseGGUFWeightsAdapter, GGUFWeight

_LAYER_NAMES = {
    "attn_norm": "input_layernorm",
    "post_attention_norm": "post_self_attn_layernorm",
    "ffn_norm": "post_attention_layernorm",
    "post_ffw_norm": "post_feedforward_layernorm",
    "attn_q_a_norm": "self_attn.q_a_layernorm",
    "attn_kv_a_norm": "self_attn.kv_a_layernorm",
    "attn_q_a": "self_attn.q_a_proj",
    "attn_q_b": "self_attn.q_b_proj",
    "attn_qkv": "self_attn.in_proj_qkv",
    "attn_kv_a_mqa": "self_attn.kv_a_proj_with_mqa",
    "attn_output": "self_attn.o_proj",
    "indexer.attn_k": "self_attn.indexer.wk",
    "indexer.attn_q_b": "self_attn.indexer.wq_b",
    "indexer.k_norm": "self_attn.indexer.k_norm",
    "indexer.proj": "self_attn.indexer.weights_proj",
    "ssm_norm": "self_attn.norm",
    "ssm_out": "self_attn.out_proj",
    "ssm_conv1d": "self_attn.conv1d",
    "ssm_beta": "self_attn.in_proj_b",
    "ssm_alpha": "self_attn.in_proj_a",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
    "ffn_gate_shexp": "mlp.shared_experts.gate_proj",
    "ffn_up_shexp": "mlp.shared_experts.up_proj",
    "ffn_down_shexp": "mlp.shared_experts.down_proj",
    "ffn_gate_inp": "mlp.gate",
    "ffn_gate_exps": "mlp.experts.0.gate_proj",
    "ffn_up_exps": "mlp.experts.0.up_proj",
    "ffn_down_exps": "mlp.experts.0.down_proj",
    "nextn.eh_proj": "eh_proj",
    "nextn.enorm": "enorm",
    "nextn.hnorm": "hnorm",
    "nextn.embed_tokens": "embed_tokens",
    "nextn.shared_head_head": "shared_head.head",
    "nextn.shared_head_norm": "shared_head.norm",
    "ssm_a": "self_attn.A_log",
    "ssm_dt": "self_attn.dt_bias",
    "exp_probs_b": "mlp.gate.e_score_correction_bias",
}

# Components written separately in GGUF and merged by the native model.
_KV_COMPONENTS = {"attn_k_b": "k", "attn_v_b": "v"}
_DECODED_PROJECTIONS = frozenset(
    {
        "indexer.attn_k",
        "indexer.proj",
        "nextn.eh_proj",
    }
)
_BARE_NAMES = {"ssm_a", "ssm_dt", "exp_probs_b"}


def _projection_name(name: str, table: dict[str, str]) -> str | None:
    stem, separator, suffix = name.rpartition(".")
    if not separator:
        return table.get(name)
    if stem in _BARE_NAMES:
        return table[stem]
    if stem in table:
        return f"{table[stem]}.{suffix}"
    for tail, projection in (
        ("_gate_up", "gate_up_projection"),
        ("_gate_down", "gate_down_projection"),
    ):
        if stem.endswith(tail) and (base := stem.removesuffix(tail)) in table:
            return f"{table[base]}.{projection}.{suffix}"
    return None


class GigaChat4GGUFAdapter(BaseGGUFWeightsAdapter):
    """Load packed GigaChat 4 weights and reconstruct the native MLA projection."""

    transform_uses_raw_names = True
    use_mmap_tensor_views = True

    def __init__(self) -> None:
        self.weight_names: dict[str, tuple[str, str | None]] = {}
        self.decoded_names: set[str] = set()

    @classmethod
    def matches(cls, config) -> bool:
        return config.model_type in ("gigachat4", "gigachat4_mtp")

    @classmethod
    def architecture(cls, config) -> str:
        return (
            "GigaChat4MTPModel"
            if config.model_type == "gigachat4_mtp"
            else "GigaChat4ForCausalLM"
        )

    def build_name_map(self, files: GGUFModelFiles, model_config) -> dict[str, str]:
        config = model_config.hf_config.get_text_config()
        is_draft = config.model_type == "gigachat4_mtp"
        attention_layers = set(config.full_attention_layers)
        weights = {}
        unquantized = set()
        decoded = set()
        names = get_gguf_tensor_names(files.backbone)
        for raw_name in sorted(names):
            part = None
            if raw_name.startswith("blk."):
                _, layer, suffix = raw_name.split(".", 2)
                layer_index = int(layer)
                if is_draft != (layer_index >= config.num_hidden_layers):
                    continue
                prefix = f"model.layers.{layer}."
                stem = suffix.removesuffix(".weight")
                if stem == "attn_gate":
                    projection = (
                        "gate_proj"
                        if layer_index in attention_layers or is_draft
                        else "in_proj_z"
                    )
                    target = f"{prefix}self_attn.{projection}.weight"
                elif stem in _KV_COMPONENTS:
                    part = _KV_COMPONENTS[stem]
                    target = f"{prefix}self_attn.kv_b_proj.weight"
                    decoded.add(raw_name)
                else:
                    mapped = _projection_name(suffix, _LAYER_NAMES)
                    if mapped is None:
                        raise ValueError(f"Unrecognized GigaChat 4 tensor: {raw_name}")
                    target = prefix + mapped
                    if stem in _DECODED_PROJECTIONS:
                        decoded.add(raw_name)
            else:
                if is_draft:
                    continue
                target = _projection_name(
                    raw_name,
                    {
                        "token_embd": "model.embed_tokens",
                        "output": "lm_head",
                        "output_norm": "model.norm",
                    },
                )
                if target is None:
                    raise ValueError(f"Unrecognized GigaChat 4 tensor: {raw_name}")
            weights[raw_name] = (target, part)
            if raw_name in decoded:
                unquantized.add(target.removesuffix(".weight"))

        self.weight_names = weights
        self.decoded_names = decoded
        self.extra_unquantized_modules = tuple(sorted(unquantized))
        name_map = {raw: target for raw, (target, _) in weights.items()}
        if is_draft:
            # The first NextN block supplies the predictor's shared embedding.
            embed = f"blk.{config.num_hidden_layers}.nextn.embed_tokens.weight"
            if embed in name_map:
                name_map[embed] = "model.embed_tokens.weight"
        return name_map

    def transform_weights(
        self, weights: Iterable[GGUFWeight], model_config
    ) -> Iterable[GGUFWeight]:
        quant_types = {}
        pending: dict[str, dict[str, torch.Tensor]] = {}
        for raw_name, value in weights:
            type_entry = raw_name.endswith(".weight_type")
            key = raw_name.removesuffix("_type") if type_entry else raw_name
            target, part = self.weight_names[key]
            if key not in self.decoded_names:
                if type_entry:
                    target += "_type"
                elif target.endswith(".A_log"):
                    value = (-value).log()
                elif target.endswith(".conv1d.weight"):
                    value = value.unsqueeze(1)
                for name, tensor in split_stacked_experts(((target, value),)):
                    if ".experts." in name and tensor.is_floating_point():
                        tensor = tensor.to(model_config.dtype)
                    yield name, tensor
                continue
            if type_entry:
                quant_types[key] = gguf.GGMLQuantizationType(value.item())
                continue
            if quant_type := quant_types.pop(key, None):
                value = torch.from_numpy(
                    gguf.quants.dequantize(value.numpy(), quant_type)
                )
            if part is not None:
                components = pending.setdefault(target, {})
                components[part] = value
                if len(components) < 2:
                    continue
                pending.pop(target)
                value = torch.cat(
                    [components["k"].transpose(1, 2), components["v"]], dim=1
                ).flatten(0, 1)
            yield target, value
        if pending or quant_types:
            raise ValueError(
                "Incomplete GigaChat 4 GGUF projection or quantization metadata"
            )
