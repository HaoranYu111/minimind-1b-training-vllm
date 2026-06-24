import math
import torch
from torch import nn


DEFAULT_LORA_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


class LoRA(nn.Module):
    def __init__(self, in_features, out_features, rank, alpha=None, dropout=0.0):
        super().__init__()
        self.rank = int(rank)
        self.alpha = float(alpha if alpha is not None else rank)
        self.scaling = self.alpha / max(self.rank, 1)
        self.dropout = nn.Dropout(dropout) if dropout and dropout > 0 else nn.Identity()
        self.A = nn.Linear(in_features, self.rank, bias=False)
        self.B = nn.Linear(self.rank, out_features, bias=False)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)

    def forward(self, x):
        return self.B(self.A(self.dropout(x))) * self.scaling


class LoRALinear(nn.Module):
    def __init__(self, base_layer, rank=16, alpha=None, dropout=0.0):
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError(f"LoRALinear 只能包装 nn.Linear，收到 {type(base_layer)!r}")
        self.base_layer = base_layer
        self.lora = LoRA(
            base_layer.in_features,
            base_layer.out_features,
            rank=rank,
            alpha=alpha,
            dropout=dropout,
        )
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features

    @property
    def weight(self):
        return self.base_layer.weight

    @property
    def bias(self):
        return self.base_layer.bias

    def forward(self, x):
        return self.base_layer(x) + self.lora(x)


def _get_parent_module(model, module_name):
    parent = model
    parts = module_name.split(".")
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def _matches_target(module_name, target_modules):
    return any(module_name == target or module_name.endswith(f".{target}") for target in target_modules)


def apply_lora(model, rank=16, alpha=None, dropout=0.0, target_modules=None):
    target_modules = tuple(target_modules or DEFAULT_LORA_TARGET_MODULES)
    replaced = []

    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if isinstance(module, LoRALinear):
            continue
        if not _matches_target(name, target_modules):
            continue
        parent, child_name = _get_parent_module(model, name)
        lora_layer = LoRALinear(module, rank=rank, alpha=alpha, dropout=dropout)
        setattr(parent, child_name, lora_layer)
        replaced.append(name)

    return replaced


def mark_only_lora_as_trainable(model):
    lora_params = []
    for name, param in model.named_parameters():
        param.requires_grad = ".lora." in name
        if param.requires_grad:
            lora_params.append(param)
    return lora_params


def lora_state_dict(model):
    raw_model = model.module if hasattr(model, "module") else model
    raw_model = getattr(raw_model, "_orig_mod", raw_model)
    return {
        name: param.detach().cpu().half()
        for name, param in raw_model.state_dict().items()
        if ".lora." in name
    }


def load_lora(model, path, strict=False):
    state_dict = torch.load(path, map_location="cpu")
    state_dict = {(k[7:] if k.startswith("module.") else k): v for k, v in state_dict.items()}
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if strict:
        unexpected_lora = [k for k in unexpected if ".lora." in k]
        missing_lora = [k for k in missing if ".lora." in k]
        if missing_lora or unexpected_lora:
            raise RuntimeError(f"LoRA 权重不匹配：missing={missing_lora}, unexpected={unexpected_lora}")
    return missing, unexpected


def save_lora(model, path):
    torch.save(lora_state_dict(model), path)


def merge_lora(model, lora_path, save_path):
    load_lora(model, lora_path)
    raw_model = model.module if hasattr(model, "module") else model
    raw_model = getattr(raw_model, "_orig_mod", raw_model)
    state_dict = {}

    for name, module in raw_model.named_modules():
        if isinstance(module, LoRALinear):
            merged = module.base_layer.weight.data.float()
            delta = module.lora.B.weight.data.float() @ module.lora.A.weight.data.float()
            merged = merged + delta * module.lora.scaling
            state_dict[f"{name}.weight"] = merged.cpu().half()
            if module.base_layer.bias is not None:
                state_dict[f"{name}.bias"] = module.base_layer.bias.data.cpu().half()

    for name, tensor in raw_model.state_dict().items():
        if ".lora." in name or ".base_layer." in name:
            continue
        state_dict[name] = tensor.cpu().half()

    torch.save(state_dict, save_path)
