import os
import sys

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse
import json
import time
from contextlib import nullcontext
from datetime import datetime

import torch
import torch.distributed as dist
from torch import optim
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, random_split
from transformers import AutoTokenizer

from dataset.lm_dataset import SFTDataset
from model.model_lora import apply_lora, mark_only_lora_as_trainable, save_lora
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from trainer.trainer_utils import setup_seed


PEAK_TFLOPS_4090 = 165.2e12  # RTX 4090 稠密 BF16 / FP32 累加峰值（MFU 分母）


def is_main():
    return (not dist.is_initialized()) or dist.get_rank() == 0


def log_main(msg):
    if is_main():
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def fmt_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def init_ddp():
    if int(os.environ.get("RANK", "-1")) == -1:
        return 0, 1
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank, dist.get_world_size()


def parse_csv(value):
    return [item.strip() for item in value.split(",") if item.strip()]


def read_latest_tag(checkpoint_dir):
    latest_path = os.path.join(checkpoint_dir, "latest")
    if not os.path.exists(latest_path):
        return None
    with open(latest_path, "r", encoding="utf-8") as f:
        return f.read().strip() or None


def normalize_base_state_dict(state_dict):
    normalized = {}
    for key, value in state_dict.items():
        if key.startswith("_orig_mod."):
            key = key[len("_orig_mod."):]
        if key.startswith("module."):
            key = key[len("module."):]
        normalized[key] = value
    return normalized


def load_base_from_deepspeed_checkpoint(model, checkpoint_dir, tag="latest"):
    if tag == "latest":
        tag = read_latest_tag(checkpoint_dir)
    if not tag:
        raise FileNotFoundError(f"未找到 DeepSpeed checkpoint tag：{checkpoint_dir}/latest")

    state_path = os.path.join(checkpoint_dir, tag, "mp_rank_00_model_states.pt")
    if not os.path.exists(state_path):
        raise FileNotFoundError(f"未找到 DeepSpeed model state：{state_path}")

    checkpoint = torch.load(state_path, map_location="cpu", weights_only=False)
    module_state = checkpoint.get("module")
    if module_state is None:
        raise KeyError(f"{state_path} 中没有 module state")

    missing, unexpected = model.load_state_dict(normalize_base_state_dict(module_state), strict=False)
    if unexpected:
        log_main(f"加载 base checkpoint 时存在 unexpected keys: {len(unexpected)}")
    real_missing = [key for key in missing if not key.endswith("freqs_cos") and not key.endswith("freqs_sin")]
    if real_missing:
        raise RuntimeError(f"base checkpoint 缺少模型权重，示例：{real_missing[:10]}")

    return tag


def load_base_weights(model, args):
    if args.base_weight_path:
        state = torch.load(args.base_weight_path, map_location="cpu")
        missing, unexpected = model.load_state_dict(normalize_base_state_dict(state), strict=False)
        if unexpected:
            log_main(f"加载 base_weight_path 时存在 unexpected keys: {len(unexpected)}")
        real_missing = [key for key in missing if not key.endswith("freqs_cos") and not key.endswith("freqs_sin")]
        if real_missing:
            raise RuntimeError(f"base_weight_path 缺少模型权重，示例：{real_missing[:10]}")
        return args.base_weight_path

    return load_base_from_deepspeed_checkpoint(model, args.base_ds_dir, args.base_ds_tag)


def split_train_val(dataset, val_size, seed):
    total = len(dataset)
    if 0 < val_size < 1:
        val_len = max(1, int(total * val_size))
    else:
        val_len = int(val_size)
    val_len = min(max(val_len, 1), total - 1)
    train_len = total - val_len
    generator = torch.Generator().manual_seed(seed)
    return random_split(dataset, [train_len, val_len], generator=generator)


def get_lr(current_step, total_steps, peak_lr, min_ratio=0.1):
    if total_steps <= 0:
        return peak_lr
    progress = min(max(current_step / total_steps, 0.0), 1.0)
    cosine = 0.5 * (1.0 + torch.cos(torch.tensor(progress * torch.pi)).item())
    return peak_lr * (min_ratio + (1.0 - min_ratio) * cosine)


def get_current_lr(optimizer):
    try:
        return float(optimizer.param_groups[0]["lr"])
    except Exception:
        return None


def cuda_synchronize_if_needed(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def get_peak_memory_tensors(device):
    if device.type == "cuda":
        peak_gb = torch.cuda.max_memory_allocated(device) / 1e9
    else:
        peak_gb = 0.0
    t_max = torch.tensor(peak_gb, device=device)
    t_sum = torch.tensor(peak_gb, device=device)
    if dist.is_initialized():
        dist.all_reduce(t_max, op=dist.ReduceOp.MAX)
        dist.all_reduce(t_sum, op=dist.ReduceOp.SUM)
    return t_max, t_sum


def get_rank_memory_gb(device):
    if device.type != "cuda":
        return 0.0, 0.0
    return (
        torch.cuda.max_memory_allocated(device) / 1e9,
        torch.cuda.max_memory_reserved(device) / 1e9,
    )


def tensor_nbytes(tensor):
    return tensor.numel() * tensor.element_size()


def cast_frozen_to_dtype(model, dtype):
    if dtype == torch.float32:
        return 0, 0.0

    saved_bytes = 0
    cast_tensors = 0
    for param in model.parameters():
        if param.requires_grad or not torch.is_floating_point(param) or param.dtype == dtype:
            continue
        before = tensor_nbytes(param)
        param.data = param.data.to(dtype=dtype)
        saved_bytes += before - tensor_nbytes(param)
        cast_tensors += 1

    for buffer in model.buffers():
        if not torch.is_floating_point(buffer) or buffer.dtype == dtype:
            continue
        before = tensor_nbytes(buffer)
        buffer.data = buffer.data.to(dtype=dtype)
        saved_bytes += before - tensor_nbytes(buffer)
        cast_tensors += 1

    return cast_tensors, saved_bytes / 1e9


def valid_token_count(labels):
    return labels[..., 1:].ne(-100).sum()


@torch.no_grad()
def evaluate(model, loader, device, autocast_ctx, loss_chunk_size, max_batches=0):
    model.eval()
    loss_sum = torch.tensor(0.0, device=device)
    token_sum = torch.tensor(0.0, device=device)

    for batch_idx, (input_ids, labels) in enumerate(loader, start=1):
        if max_batches > 0 and batch_idx > max_batches:
            break
        input_ids = input_ids.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with autocast_ctx:
            res = model(input_ids, labels=labels, loss_chunk_size=loss_chunk_size)
            loss = res.loss + (res.aux_loss if res.aux_loss is not None else 0.0)
        tokens = valid_token_count(labels).to(loss_sum.dtype)
        loss_sum += loss.detach() * tokens
        token_sum += tokens

    if dist.is_initialized():
        dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(token_sum, op=dist.ReduceOp.SUM)

    model.train()
    return (loss_sum / token_sum.clamp_min(1.0)).item()


def save_resume_state(args, model, optimizer, scaler, epoch, global_step, base_tag, run_tag=None, log_files=None):
    os.makedirs(args.output_dir, exist_ok=True)
    lora_path = os.path.join(args.output_dir, f"{args.lora_name}_step{global_step}.pth")
    latest_lora_path = os.path.join(args.output_dir, f"{args.lora_name}_latest.pth")
    save_lora(model, lora_path)
    save_lora(model, latest_lora_path)

    resume = {
        "epoch": epoch,
        "global_step": global_step,
        "base_tag": base_tag,
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "args": vars(args),
        "run_tag": run_tag,
        "log_files": log_files or {},
    }
    resume_path = os.path.join(args.output_dir, f"{args.lora_name}_resume.pt")
    torch.save(resume, resume_path)
    log_main(f"已保存 LoRA: {lora_path}")


def main():
    parser = argparse.ArgumentParser(description="MiniMind LoRA SFT with DDP")
    parser.add_argument("--data_path", type=str, default="../dataset/sft_t2t_mini.jsonl")
    parser.add_argument("--tokenizer_path", type=str, default="../model")
    parser.add_argument("--base_ds_dir", type=str, default="../deepspeed/ds_checkpoints")
    parser.add_argument("--base_ds_tag", type=str, default="latest")
    parser.add_argument("--base_weight_path", type=str, default="../deepspeed/ds_checkpoints/minimind_final_bf16.bin")
    parser.add_argument("--output_dir", type=str, default="../sft/bin")
    parser.add_argument("--lora_name", type=str, default="lora_sft")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--accumulation_steps", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--min_lr_ratio", type=float, default=0.1)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--use_compile", type=int, default=1, choices=[0, 1])
    parser.add_argument("--activation_checkpointing", type=int, default=0, choices=[0, 1],
                        help="是否开启 block 级 activation checkpointing，以重算换显存。")
    parser.add_argument("--cast_frozen_to_dtype", type=int, default=0, choices=[0, 1],
                        help="是否把冻结的 base 参数和浮点 buffer 转成 --dtype，LoRA 可训练参数仍保持 fp32。")
    parser.add_argument("--use_loss_chunk", type=int, default=0, choices=[0, 1],
                        help="是否启用分块 lm_head + cross_entropy；显存宽裕时可设为 0 以减少额外调度开销。")
    parser.add_argument("--loss_chunk_size", type=int, default=256)
    parser.add_argument("--hidden_size", type=int, default=2048)
    parser.add_argument("--num_hidden_layers", type=int, default=22)
    parser.add_argument("--num_attention_heads", type=int, default=16)
    parser.add_argument("--num_key_value_heads", type=int, default=4)
    parser.add_argument("--max_seq_len", type=int, default=1024)
    parser.add_argument("--use_moe", type=int, default=0, choices=[0, 1])
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=float, default=32.0)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument(
        "--target_modules",
        type=str,
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        help="逗号分隔的 LoRA 目标模块；若想更轻量可传 q_proj,k_proj,v_proj,o_proj",
    )
    parser.add_argument("--val_size", type=float, default=5000)
    parser.add_argument("--eval_interval", type=int, default=1000)
    parser.add_argument("--eval_max_batches", type=int, default=200)
    parser.add_argument("--log_dir", type=str, default="../sft/bin",
                        help="性能日志目录；为空时写入 output_dir/logs。")
    parser.add_argument("--log_interval", type=int, default=20,
                        help="每多少 optimizer step 写一次 interval 粒度 jsonl 指标。")
    parser.add_argument("--progress_interval", type=int, default=20,
                        help="每多少 optimizer step 在控制台打印一次进度；0 表示关闭。")
    parser.add_argument("--step_log_interval", type=int, default=1,
                        help="每多少 optimizer step 写一次 step 粒度 jsonl 日志；0 表示关闭。")
    parser.add_argument("--save_interval", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    effective_loss_chunk_size = args.loss_chunk_size if args.use_loss_chunk == 1 else 0
    if not args.log_dir:
        args.log_dir = os.path.join(args.output_dir, "logs")

    local_rank, world_size = init_ddp()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    setup_seed(args.seed + (dist.get_rank() if dist.is_initialized() else 0))
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    if args.dtype == "bfloat16":
        dtype = torch.bfloat16
    elif args.dtype == "float16":
        dtype = torch.float16
    else:
        dtype = torch.float32
    autocast_ctx = nullcontext() if device.type == "cpu" or dtype == torch.float32 else torch.cuda.amp.autocast(dtype=dtype)
    scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype == "float16"))

    config = MiniMindConfig(
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_hidden_layers,
        num_attention_heads=args.num_attention_heads,
        num_key_value_heads=args.num_key_value_heads,
        max_seq_len=args.max_seq_len,
        use_moe=bool(args.use_moe),
        activation_checkpointing=bool(args.activation_checkpointing),
    )

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)
    model = MiniMindForCausalLM(config)
    base_tag = load_base_weights(model, args)
    log_main(f"已加载 base 权重：{base_tag}")

    target_modules = parse_csv(args.target_modules)
    replaced = apply_lora(
        model,
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
        target_modules=target_modules,
    )
    lora_params = mark_only_lora_as_trainable(model)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in lora_params)
    log_main(f"LoRA target modules: {target_modules}")
    log_main(f"LoRA replaced modules: {len(replaced)}")
    log_main(f"total_params={total_params / 1e6:.3f}M | trainable_lora={trainable_params / 1e6:.3f}M "
             f"({100.0 * trainable_params / total_params:.3f}%)")

    frozen_cast_tensors = 0
    frozen_cast_saved_gb = 0.0
    if args.cast_frozen_to_dtype == 1:
        frozen_cast_tensors, frozen_cast_saved_gb = cast_frozen_to_dtype(model, dtype)
        log_main(f"frozen params/buffers cast to {args.dtype}: tensors={frozen_cast_tensors}, "
                 f"estimated_saved={frozen_cast_saved_gb:.3f}GB")

    model.to(device)
    if args.activation_checkpointing == 1:
        log_main("activation checkpointing enabled")
    if args.use_compile == 1:
        model = torch.compile(model)
        log_main("torch.compile enabled")

    if dist.is_initialized():
        model = DistributedDataParallel(model, device_ids=[local_rank], find_unused_parameters=False)

    optimizer = optim.AdamW(lora_params, lr=args.learning_rate, betas=(0.9, 0.95), weight_decay=0.0)

    dataset = SFTDataset(args.data_path, tokenizer, max_length=args.max_seq_len)
    train_ds, val_ds = split_train_val(dataset, args.val_size, args.seed)
    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=dist.get_rank(), shuffle=True) if dist.is_initialized() else None
    val_sampler = DistributedSampler(val_ds, num_replicas=world_size, rank=dist.get_rank(), shuffle=False) if dist.is_initialized() else None
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=train_sampler,
        shuffle=train_sampler is None,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        sampler=val_sampler,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    steps_per_epoch = len(train_loader) // max(args.accumulation_steps, 1)
    total_steps = steps_per_epoch * args.epochs
    tokens_per_opt_step = args.batch_size * args.max_seq_len * world_size * max(args.accumulation_steps, 1)
    # LoRA 只更新低秩参数，但 forward/backward 仍经过完整主干；MFU 使用全模型参数量近似。
    L, H = args.num_hidden_layers, args.num_attention_heads
    Q = args.hidden_size // args.num_attention_heads
    flops_per_token = 6 * total_params + 12 * L * H * Q * args.max_seq_len
    run_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    step_log_path = os.path.join(args.log_dir, f"steps_{run_tag}.jsonl")
    interval_log_path = os.path.join(args.log_dir, f"metrics_{run_tag}.jsonl")
    summary_path = os.path.join(args.log_dir, f"summary_{run_tag}.json")
    log_files = {
        "step_log_path": step_log_path if args.step_log_interval > 0 else None,
        "interval_log_path": interval_log_path if args.log_interval > 0 else None,
        "summary_path": summary_path,
    }
    log_main(f"dataset train={len(train_ds)} | val={len(val_ds)} | world_size={world_size}")
    log_main(f"steps_per_epoch={steps_per_epoch} | total_steps={total_steps}")
    if is_main():
        if args.step_log_interval > 0:
            log_main(f"step 粒度日志: {step_log_path} | 每 {args.step_log_interval} 个 optimizer step 写一次")
        else:
            log_main("step 粒度日志已关闭：--step_log_interval=0")
        if args.log_interval > 0:
            log_main(f"interval 粒度日志: {interval_log_path} | 每 {args.log_interval} 个 optimizer step 写一次")
        else:
            log_main("interval 粒度日志已关闭：--log_interval=0")
    if effective_loss_chunk_size > 0:
        log_main(f"loss chunk enabled: loss_chunk_size={effective_loss_chunk_size}")
    else:
        log_main("loss chunk disabled")

    started_at = datetime.now()
    t_end_to_end_0 = time.time()
    global_step = 0
    global_micro_step = 0
    global_tokens_seen = 0
    optimizer.zero_grad(set_to_none=True)
    model.train()

    iv_step_times = []
    iv_loss_sum, iv_loss_cnt = 0.0, 0
    g_loss_sum, g_loss_cnt = 0.0, 0
    g_step_time_sum = 0.0

    def flush_interval():
        nonlocal iv_step_times, iv_loss_sum, iv_loss_cnt
        if args.log_interval <= 0:
            return
        if not iv_step_times:
            return
        step_time_max = max(iv_step_times)
        n_steps = len(iv_step_times)
        avg_step_time = sum(iv_step_times) / n_steps
        tps = tokens_per_opt_step / max(avg_step_time, 1e-9)
        achieved_tflops = flops_per_token * tps / 1e12
        mfu = 100.0 * (flops_per_token * tps) / (PEAK_TFLOPS_4090 * world_size)
        t_max, t_sum = get_peak_memory_tensors(device)
        rec = {
            "global_opt_step": global_step,
            "loss": round(iv_loss_sum / max(iv_loss_cnt, 1), 5),
            "learning_rate": get_current_lr(optimizer),
            "interval_global_tokens_per_step": tokens_per_opt_step,
            "interval_global_step_time_max_s": round(step_time_max, 5),
            "interval_achieved_tflops": round(achieved_tflops, 2),
            "interval_achieved_mfu": round(mfu, 2),
            "interval_communication_time_per_step_s_approx": None,
            "interval_communication_compute_overlap_ratio_approx": None,
            "peak_memory_max_GB": round(float(t_max.item()), 3),
            "peak_memory_sum_GB": round(float(t_sum.item()), 3),
            "interval_global_tokens_seen": global_tokens_seen,
        }
        if is_main():
            with open(interval_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log_main(f"step {global_step} | loss {rec['loss']} | mfu {rec['interval_achieved_mfu']}% "
                     f"| tps {tps:,.0f} | peak {rec['peak_memory_max_GB']}GB")
        iv_step_times = []
        iv_loss_sum, iv_loss_cnt = 0.0, 0

    for epoch in range(args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        usable_micro_batches = (len(train_loader) // max(args.accumulation_steps, 1)) * max(args.accumulation_steps, 1)
        epoch_opt_step = 0
        t_step_0 = time.time()
        for micro_step, (input_ids, labels) in enumerate(train_loader, start=1):
            if micro_step > usable_micro_batches:
                break
            input_ids = input_ids.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            should_step = micro_step % args.accumulation_steps == 0
            sync_ctx = model.no_sync() if dist.is_initialized() and not should_step else nullcontext()

            with sync_ctx:
                with autocast_ctx:
                    res = model(input_ids, labels=labels, loss_chunk_size=effective_loss_chunk_size)
                    loss = res.loss + (res.aux_loss if res.aux_loss is not None else 0.0)
                    scaled_loss = loss / args.accumulation_steps
                scaler.scale(scaled_loss).backward()

            global_micro_step += 1
            loss_val = loss.item()
            g_loss_sum += loss_val
            g_loss_cnt += 1
            iv_loss_sum += loss_val
            iv_loss_cnt += 1

            if should_step:
                global_step += 1
                epoch_opt_step += 1
                global_tokens_seen += tokens_per_opt_step

                lr = get_lr(global_step, total_steps, args.learning_rate, args.min_lr_ratio)
                for group in optimizer.param_groups:
                    group["lr"] = lr

                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(lora_params, args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

                cuda_synchronize_if_needed(device)
                step_time = time.time() - t_step_0
                t_step_0 = time.time()
                iv_step_times.append(step_time)
                g_step_time_sum += step_time

                cur_tps = tokens_per_opt_step / max(step_time, 1e-9)
                cur_mfu = 100.0 * (flops_per_token * cur_tps) / (PEAK_TFLOPS_4090 * world_size)
                avg_step_time = g_step_time_sum / max(global_step, 1)
                avg_tps = global_tokens_seen / max(g_step_time_sum, 1e-9)
                avg_mfu = 100.0 * (flops_per_token * avg_tps) / (PEAK_TFLOPS_4090 * world_size)
                progress = 100.0 * global_step / max(total_steps, 1)
                remain_steps = max(total_steps - global_step, 0)
                eta_s = avg_step_time * remain_steps
                elapsed_s = time.time() - t_end_to_end_0
                rank_mem_gb, rank_reserved_gb = get_rank_memory_gb(device)
                avg_loss = g_loss_sum / max(g_loss_cnt, 1)

                step_rec = {
                    "type": "optimizer_step",
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "run_tag": run_tag,
                    "epoch": epoch + 1,
                    "epochs": args.epochs,
                    "epoch_opt_step": epoch_opt_step,
                    "steps_per_epoch": steps_per_epoch,
                    "global_opt_step": global_step,
                    "total_num_steps": total_steps,
                    "progress_percent": round(progress, 4),
                    "micro_step": global_micro_step,
                    "loss": round(loss_val, 6),
                    "avg_loss": round(avg_loss, 6),
                    "learning_rate": lr,
                    "step_time_s": round(step_time, 6),
                    "avg_step_time_s": round(avg_step_time, 6),
                    "micro_steps_per_opt_step": args.accumulation_steps,
                    "avg_micro_step_time_s_approx": round(step_time / max(args.accumulation_steps, 1), 6),
                    "tokens_per_opt_step": tokens_per_opt_step,
                    "tokens_per_second": round(cur_tps, 3),
                    "avg_tokens_per_second": round(avg_tps, 3),
                    "achieved_tflops": round(flops_per_token * cur_tps / 1e12, 4),
                    "mfu_percent": round(cur_mfu, 4),
                    "avg_mfu_percent": round(avg_mfu, 4),
                    "rank0_memory_allocated_GB": round(rank_mem_gb, 4),
                    "rank0_memory_reserved_GB": round(rank_reserved_gb, 4),
                    "elapsed_s": round(elapsed_s, 3),
                    "eta_s": round(eta_s, 3),
                    "communication_time_per_step_s_approx": None,
                    "communication_compute_overlap_ratio_approx": None,
                }

                if is_main() and args.step_log_interval > 0:
                    if (
                        global_step == 1
                        or global_step % args.step_log_interval == 0
                        or global_step == total_steps
                    ):
                        with open(step_log_path, "a", encoding="utf-8") as f:
                            f.write(json.dumps(step_rec, ensure_ascii=False) + "\n")

                if is_main() and args.progress_interval > 0:
                    if (
                        global_step == 1
                        or global_step % args.progress_interval == 0
                        or global_step == total_steps
                    ):
                        log_main(
                            f"[train] "
                            f"epoch {epoch + 1}/{args.epochs} "
                            f"epoch_step {epoch_opt_step}/{steps_per_epoch} | "
                            f"global_step {global_step}/{total_steps} "
                            f"({progress:.2f}%) | "
                            f"micro_step {global_micro_step} | "
                            f"loss {loss_val:.4f} "
                            f"avg_loss {avg_loss:.4f} | "
                            f"lr {lr:.3e} | "
                            f"step_time {step_time:.3f}s "
                            f"avg_step {avg_step_time:.3f}s | "
                            f"tok/s {cur_tps:,.0f} "
                            f"avg_tok/s {avg_tps:,.0f} | "
                            f"mfu {cur_mfu:.2f}% "
                            f"avg_mfu {avg_mfu:.2f}% | "
                            f"mem {rank_mem_gb:.2f}G/"
                            f"{rank_reserved_gb:.2f}G | "
                            f"elapsed {fmt_duration(elapsed_s)} "
                            f"eta {fmt_duration(eta_s)}"
                        )

                if args.log_interval > 0 and global_step % args.log_interval == 0:
                    flush_interval()

                if args.eval_interval > 0 and global_step % args.eval_interval == 0:
                    val_loss = evaluate(model, val_loader, device, autocast_ctx, effective_loss_chunk_size, args.eval_max_batches)
                    log_main(f"[eval] step {global_step} | val_loss {val_loss:.4f}")

                if global_step % args.save_interval == 0 and is_main():
                    save_resume_state(args, model, optimizer, scaler, epoch, global_step, base_tag, run_tag, log_files)

            del input_ids, labels, res, loss

    flush_interval()
    finished_at = datetime.now()
    end_to_end_s = time.time() - t_end_to_end_0
    t_max, t_sum = get_peak_memory_tensors(device)

    if is_main():
        session_opt_steps = max(global_step, 1)
        avg_step_time = g_step_time_sum / session_opt_steps
        global_tps = global_tokens_seen / max(g_step_time_sum, 1e-9)
        global_achieved_tflops = flops_per_token * global_tps / 1e12
        global_mfu = 100.0 * (flops_per_token * global_tps) / (PEAK_TFLOPS_4090 * world_size)
        summary = {
            "run_tag": run_tag,
            "log_files": log_files,
            "started_at": started_at.strftime("%Y-%m-%d %H:%M:%S"),
            "finished_at": finished_at.strftime("%Y-%m-%d %H:%M:%S"),
            "model_config": {
                "params_M": round(total_params / 1e6, 2),
                "trainable_lora_params_M": round(trainable_params / 1e6, 4),
                "hidden_size": args.hidden_size,
                "num_hidden_layers": args.num_hidden_layers,
                "num_attention_heads": args.num_attention_heads,
                "num_key_value_heads": args.num_key_value_heads,
                "max_seq_len": args.max_seq_len,
                "use_moe": bool(args.use_moe),
                "activation_checkpointing": bool(args.activation_checkpointing),
                "cast_frozen_to_dtype": bool(args.cast_frozen_to_dtype),
                "frozen_cast_tensors": frozen_cast_tensors,
                "frozen_cast_estimated_saved_GB": round(frozen_cast_saved_gb, 3),
                "lora_rank": args.lora_rank,
                "lora_alpha": args.lora_alpha,
                "lora_dropout": args.lora_dropout,
                "target_modules": target_modules,
            },
            "train_config": {
                "world_size": world_size,
                "train_micro_batch_size_per_gpu": args.batch_size,
                "gradient_accumulation_steps": args.accumulation_steps,
                "global_batch_tokens_per_opt_step": tokens_per_opt_step,
                "epochs": args.epochs,
                "resumed": False,
                "resume_tag": None,
                "resume_step": 0,
                "zero_stage": None,
                "bf16": args.dtype == "bfloat16",
                "optimizer": optimizer.__class__.__name__,
                "peak_lr": args.learning_rate,
                "data_path": args.data_path,
                "base_tag": base_tag,
                "loss_chunk_size": effective_loss_chunk_size,
                "activation_checkpointing": bool(args.activation_checkpointing),
                "cast_frozen_to_dtype": bool(args.cast_frozen_to_dtype),
                "peak_tflops_for_mfu": PEAK_TFLOPS_4090 / 1e12,
                "mfu_flops_param_count": "total_params",
            },
            "global_metrics": {
                "total_opt_steps": global_step,
                "total_global_tokens_seen": global_tokens_seen,
                "session_opt_steps": global_step,
                "session_global_tokens_seen": global_tokens_seen,
                "session_train_compute_time_s": round(g_step_time_sum, 2),
                "total_end_to_end_time_s": round(end_to_end_s, 2),
                "total_end_to_end_time_hour": round(end_to_end_s / 3600, 4),
                "avg_global_loss": round(g_loss_sum / max(g_loss_cnt, 1), 5),
                "avg_global_step_time_s": round(avg_step_time, 5),
                "avg_global_tokens_per_second": round(global_tps, 1),
                "avg_global_achieved_tflops": round(global_achieved_tflops, 2),
                "avg_global_mfu_percent": round(global_mfu, 2),
                "avg_global_communication_time_per_step_s_approx": None,
                "avg_global_communication_compute_overlap_ratio_approx": None,
                "peak_memory_max_GB": round(float(t_max.item()), 3),
                "peak_memory_sum_GB": round(float(t_sum.item()), 3),
            },
        }
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        save_resume_state(args, model, optimizer, scaler, args.epochs - 1, global_step, base_tag, run_tag, log_files)
        if args.step_log_interval > 0:
            log_main(f"训练完成。step 日志: {step_log_path}")
        if args.log_interval > 0:
            log_main(f"训练完成。interval 日志: {interval_log_path}")
        log_main(f"汇总文件: {summary_path}")
        log_main(f"全局 MFU: {global_mfu:.2f}% | 端到端: {end_to_end_s/3600:.2f}h")
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
