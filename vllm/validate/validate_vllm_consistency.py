import argparse
import gc
import os
import sys
from collections import OrderedDict

import torch
from transformers import AutoTokenizer

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.append(REPO_ROOT)

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM


def normalize_state_dict(state_dict):
    normalized = OrderedDict()
    for key, value in state_dict.items():
        if key.startswith("_orig_mod."):
            key = key[len("_orig_mod."):]
        if key.startswith("module."):
            key = key[len("module."):]
        normalized[key] = value
    return normalized


def resolve_dtype(dtype):
    return {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }[dtype]


def build_prompt(tokenizer, text, open_thinking=False):
    messages = [{"role": "user", "content": text}]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        open_thinking=open_thinking,
    )


def load_torch_model(args, device, dtype):
    config = MiniMindConfig(
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_hidden_layers,
        num_attention_heads=args.num_attention_heads,
        num_key_value_heads=args.num_key_value_heads,
        max_position_embeddings=args.max_position_embeddings,
        use_moe=bool(args.use_moe),
    )
    model = MiniMindForCausalLM(config)
    state = torch.load(args.torch_weight_path, map_location="cpu")
    missing, unexpected = model.load_state_dict(normalize_state_dict(state), strict=False)
    real_missing = [key for key in missing if not key.endswith("freqs_cos") and not key.endswith("freqs_sin")]
    if real_missing or unexpected:
        raise RuntimeError(f"权重不匹配：missing={real_missing[:10]}, unexpected={unexpected[:10]}")
    return model.to(device=device, dtype=dtype).eval()


@torch.inference_mode()
def torch_next_token_stats(model, tokenizer, prompt_text, device, top_k):
    inputs = tokenizer(prompt_text, return_tensors="pt").to(device)
    outputs = model(inputs["input_ids"], attention_mask=inputs.get("attention_mask"), use_cache=False)
    logits = outputs.logits[:, -1, :].float()
    logprobs = torch.log_softmax(logits, dim=-1)[0]
    top = torch.topk(logprobs, k=top_k)
    return {
        "prompt_len": int(inputs["input_ids"].shape[1]),
        "top_ids": top.indices.detach().cpu().tolist(),
        "top_logprobs": top.values.detach().cpu().tolist(),
        "argmax_id": int(top.indices[0].item()),
        "argmax_text": tokenizer.decode([int(top.indices[0].item())]),
    }


@torch.inference_mode()
def torch_greedy_generate(model, tokenizer, prompt_text, device, max_new_tokens):
    inputs = tokenizer(prompt_text, return_tensors="pt").to(device)
    generated = model.generate(
        inputs=inputs["input_ids"],
        attention_mask=inputs.get("attention_mask"),
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=1.0,
        top_p=1.0,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )[0]
    new_ids = generated[inputs["input_ids"].shape[1]:].detach().cpu().tolist()
    return new_ids, tokenizer.decode(new_ids, skip_special_tokens=True)


def vllm_generate(llm, prompt_text, max_new_tokens, temperature, top_logprobs=None):
    from vllm import SamplingParams

    kwargs = {
        "max_tokens": max_new_tokens,
        "temperature": temperature,
        "top_p": 1.0,
        "skip_special_tokens": False,
    }
    if top_logprobs is not None:
        kwargs.update({
            "logprobs": top_logprobs,
            "prompt_logprobs": 0,
        })
    outputs = llm.generate([prompt_text], SamplingParams(**kwargs), use_tqdm=False)
    return outputs[0].outputs[0]


def extract_vllm_first_step_top(output):
    if not output.logprobs:
        return None
    first = output.logprobs[0]
    rows = []
    for token_id, item in first.items():
        rows.append((int(token_id), float(item.logprob), item.decoded_token))
    rows.sort(key=lambda row: row[1], reverse=True)
    return rows


def compare_topk(torch_stats, vllm_top, atol, require_logprob_close):
    if vllm_top is None:
        return False, "vLLM 没有返回 logprobs"
    torch_ids = torch_stats["top_ids"]
    vllm_ids = [row[0] for row in vllm_top[:len(torch_ids)]]
    same_ids = torch_ids == vllm_ids
    max_abs_diff = 0.0
    diffs = []
    torch_lp = dict(zip(torch_stats["top_ids"], torch_stats["top_logprobs"]))
    for token_id, v_lp, _ in vllm_top:
        if token_id in torch_lp:
            diff = abs(torch_lp[token_id] - v_lp)
            max_abs_diff = max(max_abs_diff, diff)
            diffs.append(diff)
    logprob_close = max_abs_diff <= atol
    ok = same_ids and (logprob_close or not require_logprob_close)
    return ok, (
        f"same_top_ids={same_ids}, logprob_close={logprob_close}, "
        f"max_abs_logprob_diff={max_abs_diff:.6g}, overlap={len(diffs)}"
    )


def main():
    parser = argparse.ArgumentParser(description="Validate vLLM MiniMind output against native PyTorch model on GPU.")
    parser.add_argument("--model_dir", default=os.path.join(REPO_ROOT, "vllm/minimind-sft-bf16"))
    parser.add_argument("--torch_weight_path", default=os.path.join(REPO_ROOT, "sft/weights/minimind_lora_sft_merged_bf16.bin"))
    parser.add_argument("--dtype", default="bfloat16", choices=["bf16", "bfloat16", "fp16", "float16", "fp32", "float32"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    parser.add_argument("--max_model_len", type=int, default=1024)
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--logprob_atol", type=float, default=2e-2)
    parser.add_argument("--require_logprob_close", action="store_true",
                        help="默认只把 top-k token 顺序作为硬性条件；开启后 logprob 差异超过 --logprob_atol 也判失败。")
    parser.add_argument("--open_thinking", action="store_true")
    parser.add_argument("--hidden_size", type=int, default=2048)
    parser.add_argument("--num_hidden_layers", type=int, default=22)
    parser.add_argument("--num_attention_heads", type=int, default=16)
    parser.add_argument("--num_key_value_heads", type=int, default=4)
    parser.add_argument("--max_position_embeddings", type=int, default=32768)
    parser.add_argument("--use_moe", type=int, default=0, choices=[0, 1])
    parser.add_argument(
        "--prompts",
        nargs="*",
        default=[
            "你好，请介绍一下你自己。",
            "请用 Python 写一个计算斐波那契数列的函数。",
            "为什么天空是蓝色的？",
        ],
    )
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用。请在能访问 GPU 的环境中运行。")

    os.environ.setdefault("HF_HOME", os.path.join(REPO_ROOT, ".hf-cache"))
    os.environ.setdefault("TRANSFORMERS_CACHE", os.path.join(REPO_ROOT, ".hf-cache"))

    dtype = resolve_dtype(args.dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)

    torch_results = []
    torch_model = load_torch_model(args, args.device, dtype)
    for raw_prompt in args.prompts:
        prompt = build_prompt(tokenizer, raw_prompt, open_thinking=args.open_thinking)
        print(f"[torch] collecting reference for: {raw_prompt}")
        torch_stats = torch_next_token_stats(torch_model, tokenizer, prompt, args.device, args.top_k)
        torch_ids, torch_text = torch_greedy_generate(
            torch_model, tokenizer, prompt, args.device, args.max_new_tokens)
        torch_results.append({
            "raw_prompt": raw_prompt,
            "prompt": prompt,
            "stats": torch_stats,
            "ids": torch_ids,
            "text": torch_text,
        })

    del torch_model
    gc.collect()
    if args.device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    from vllm import LLM
    llm = LLM(
        model=args.model_dir,
        dtype="bfloat16" if dtype == torch.bfloat16 else "float16" if dtype == torch.float16 else "float32",
        trust_remote_code=True,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=True,
    )

    all_ok = True
    for ref in torch_results:
        raw_prompt = ref["raw_prompt"]
        prompt = ref["prompt"]
        print("=" * 100)
        print(f"prompt: {raw_prompt}")

        torch_stats = ref["stats"]
        vllm_first = vllm_generate(llm, prompt, max_new_tokens=1, temperature=0.0, top_logprobs=args.top_k)
        vllm_top = extract_vllm_first_step_top(vllm_first)
        ok_top, msg = compare_topk(torch_stats, vllm_top, args.logprob_atol, args.require_logprob_close)
        all_ok = all_ok and ok_top

        print(f"prompt_len: {torch_stats['prompt_len']}")
        print(f"torch argmax: id={torch_stats['argmax_id']} text={torch_stats['argmax_text']!r}")
        if vllm_top:
            print(f"vllm  argmax: id={vllm_top[0][0]} text={vllm_top[0][2]!r}")
        print(f"logits/top-k check: {'PASS' if ok_top else 'FAIL'} | {msg}")

        torch_ids = ref["ids"]
        torch_text = ref["text"]
        vllm_gen = vllm_generate(llm, prompt, max_new_tokens=args.max_new_tokens, temperature=0.0)
        vllm_ids = list(vllm_gen.token_ids)
        same_ids = torch_ids == vllm_ids
        all_ok = all_ok and same_ids
        print(f"greedy token ids: {'PASS' if same_ids else 'FAIL'} | torch_len={len(torch_ids)} vllm_len={len(vllm_ids)}")
        if not same_ids:
            first_diff = next((i for i, (a, b) in enumerate(zip(torch_ids, vllm_ids)) if a != b), None)
            print(f"first_diff_index: {first_diff}")
            print(f"torch ids[:16]: {torch_ids[:16]}")
            print(f"vllm  ids[:16]: {vllm_ids[:16]}")
        print(f"torch text: {torch_text!r}")
        print(f"vllm  text: {vllm_gen.text!r}")

    print("=" * 100)
    print(f"FINAL: {'PASS' if all_ok else 'FAIL'}")
    raise SystemExit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
