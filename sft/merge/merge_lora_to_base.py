import argparse
import os
import sys
from collections import OrderedDict

import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from model.model_lora import LoRALinear, apply_lora, load_lora
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def parse_csv(value):
    return [item.strip() for item in value.split(",") if item.strip()]


def resolve_path(path):
    if os.path.isabs(path):
        return path
    return os.path.abspath(os.path.join(SCRIPT_DIR, path))


def normalize_state_dict(state_dict):
    normalized = OrderedDict()
    for key, value in state_dict.items():
        if key.startswith("_orig_mod."):
            key = key[len("_orig_mod."):]
        if key.startswith("module."):
            key = key[len("module."):]
        normalized[key] = value
    return normalized


def load_base_model(args):
    config = MiniMindConfig(
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_hidden_layers,
        num_attention_heads=args.num_attention_heads,
        num_key_value_heads=args.num_key_value_heads,
        max_seq_len=args.max_seq_len,
        use_moe=bool(args.use_moe),
    )
    model = MiniMindForCausalLM(config)

    base_state = torch.load(args.base_weight_path, map_location="cpu")
    missing, unexpected = model.load_state_dict(normalize_state_dict(base_state), strict=False)
    real_missing = [key for key in missing if not key.endswith("freqs_cos") and not key.endswith("freqs_sin")]
    if real_missing:
        raise RuntimeError(f"base 权重缺少模型参数，示例：{real_missing[:10]}")
    if unexpected:
        print(f"警告：base 权重存在 unexpected keys: {len(unexpected)}")
    return model


def merge_lora_weights(model, output_dtype):
    merged_state = OrderedDict()
    raw_model = getattr(model, "_orig_mod", model)

    for name, module in raw_model.named_modules():
        if not isinstance(module, LoRALinear):
            continue
        base_weight = module.base_layer.weight.detach().float()
        lora_a = module.lora.A.weight.detach().float()
        lora_b = module.lora.B.weight.detach().float()
        delta = lora_b @ lora_a
        merged_state[f"{name}.weight"] = (base_weight + delta * module.lora.scaling).to(output_dtype).cpu()
        if module.base_layer.bias is not None:
            merged_state[f"{name}.bias"] = module.base_layer.bias.detach().to(output_dtype).cpu()

    for name, tensor in raw_model.state_dict().items():
        if ".lora." in name or ".base_layer." in name:
            continue
        if torch.is_tensor(tensor) and torch.is_floating_point(tensor):
            merged_state[name] = tensor.detach().to(output_dtype).cpu()
        elif torch.is_tensor(tensor):
            merged_state[name] = tensor.detach().cpu()
        else:
            merged_state[name] = tensor

    return merged_state


def main():
    parser = argparse.ArgumentParser(description="Merge MiniMind LoRA SFT weights into base model weights.")
    parser.add_argument("--base_weight_path", type=str, default="../../deepspeed/ds_checkpoints/minimind_final_bf16.bin")
    parser.add_argument("--lora_weight_path", type=str, default="../weights/lora_sft_latest.pth")
    parser.add_argument("--output_path", type=str, default="../weights/minimind_lora_sft_merged_bf16.bin")
    parser.add_argument("--output_dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--hidden_size", type=int, default=2048)
    parser.add_argument("--num_hidden_layers", type=int, default=22)
    parser.add_argument("--num_attention_heads", type=int, default=16)
    parser.add_argument("--num_key_value_heads", type=int, default=4)
    parser.add_argument("--max_seq_len", type=int, default=1024)
    parser.add_argument("--use_moe", type=int, default=0, choices=[0, 1])
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=float, default=32.0)
    parser.add_argument("--lora_dropout", type=float, default=0.0)
    parser.add_argument(
        "--target_modules",
        type=str,
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    )
    args = parser.parse_args()

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    output_dtype = dtype_map[args.output_dtype]
    args.base_weight_path = resolve_path(args.base_weight_path)
    args.lora_weight_path = resolve_path(args.lora_weight_path)
    args.output_path = resolve_path(args.output_path)

    model = load_base_model(args)
    replaced = apply_lora(
        model,
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
        target_modules=parse_csv(args.target_modules),
    )
    missing, unexpected = load_lora(model, args.lora_weight_path, strict=False)
    missing_lora = [key for key in missing if ".lora." in key]
    unexpected_lora = [key for key in unexpected if ".lora." in key]
    if missing_lora or unexpected_lora:
        raise RuntimeError(f"LoRA 权重不匹配：missing={missing_lora[:10]}, unexpected={unexpected_lora[:10]}")

    merged_state = merge_lora_weights(model, output_dtype)
    os.makedirs(os.path.dirname(os.path.abspath(args.output_path)), exist_ok=True)
    torch.save(merged_state, args.output_path)

    total_params = sum(t.numel() for t in merged_state.values() if torch.is_tensor(t))
    print(f"base: {args.base_weight_path}")
    print(f"lora: {args.lora_weight_path}")
    print(f"merged: {args.output_path}")
    print(f"output_dtype: {args.output_dtype}")
    print(f"lora_replaced_modules: {len(replaced)}")
    print(f"state_dict_keys: {len(merged_state)}")
    print(f"total_params_M: {total_params / 1e6:.2f}")


if __name__ == "__main__":
    main()
