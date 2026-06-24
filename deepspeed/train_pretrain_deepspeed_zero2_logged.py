"""
train_pretrain_deepspeed.py  —  MiniMind 预训练 (DeepSpeed ZeRO-2 标准范式)
==========================================================================
目标：用 DeepSpeed ZeRO-2 训练 ~1B MiniMind，并按要求记录性能指标。

要点：
  - 模型定义直接复用你仓库里真实的 MiniMind（不重写），import 路径与 train_pretrain.py 对齐。
  - 标准 DeepSpeed 范式：engine(x) -> loss -> engine.backward(loss) -> engine.step()，
    每个 micro-step 都调用，梯度累积/损失缩放/梯度裁剪/zero_grad 全部交给 ds_config。
  - ZeRO-2 不切分参数，模型按普通 PyTorch 方式构造；optimizer states / gradients 由 DeepSpeed 分片。
  - 每个 optimizer step 可写入 step 粒度 jsonl 日志，便于训练中断后继续分析；
    同时每 100 个 optimizer step 额外写 interval 粒度 jsonl 日志；
    训练结束额外写一份 summary（含模型/训练配置、端到端时间、全局聚合指标）。

启动（2×4090 无 NVLink 必须带 NCCL_P2P_DISABLE=1）：
  NCCL_P2P_DISABLE=1 deepspeed --num_gpus 2 train_pretrain_deepspeed_zero2.py \
      --deepspeed --deepspeed_config ds_config.json \
      --data_path ../dataset/pretrain_hq.jsonl \
      --hidden_size 2048 --num_hidden_layers 22 \
      --num_attention_heads 16 --num_key_value_heads 4 \
      --max_seq_len 1024 --log_dir ./ds_logs

说明：
  - train_micro_batch_size_per_gpu / gradient_accumulation_steps 由 ds_config.json 控制；
    本脚本从 engine 读回真实值用于 token 统计，避免不一致。
  - 默认关闭 DeepSpeed 自带 wall_clock_breakdown 控制台计时输出，避免 [Rank 0] time(ms) 刷屏；
    如需 DeepSpeed 内部计时，可用 --enable_ds_timer_print 打开。
"""

import os
import sys
import json
import time
import argparse
import re
from datetime import datetime

__package__ = "deepspeed"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import deepspeed
from torch.utils.data import DataLoader, DistributedSampler

# === 复用真实 MiniMind（与 train_pretrain.py 一致；若类名不同请改这一行）===
from model.model_minimind import MiniMindConfig
try:
    from model.model_minimind import MiniMindForCausalLM as MiniMindModel
except ImportError:
    # 兼容仓库里可能的命名
    from model.model_minimind import MiniMind as MiniMindModel  # type: ignore
from dataset.lm_dataset import PretrainDataset
from trainer.trainer_utils import setup_seed

try:
    from transformers import AutoTokenizer
except Exception:
    AutoTokenizer = None

PEAK_TFLOPS_4090 = 165.2e12  # RTX 4090 稠密 BF16 / FP32 累加峰值（MFU 分母）


def is_main():
    return (not torch.distributed.is_initialized()) or torch.distributed.get_rank() == 0


def log_main(msg):
    if is_main():
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def fmt_duration(seconds: float) -> str:
    """把秒数格式化成 HH:MM:SS，方便控制台观察 elapsed / ETA。"""
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def get_current_lr(optimizer, lr_scheduler=None):
    """优先从 optimizer 读取 lr，避免 scheduler 尚未启动时 get_last_lr 触发 warning。"""
    try:
        return float(optimizer.param_groups[0]["lr"])
    except Exception:
        pass

    try:
        if lr_scheduler is not None:
            return float(lr_scheduler.get_last_lr()[0])
    except Exception:
        pass

    return None


def count_params(model):
    return sum(p.ds_numel if hasattr(p, "ds_numel") else p.numel() for p in model.parameters())


def get_ds_timer_ms(engine, names):
    """从 DeepSpeed wall_clock_breakdown 计时器读取耗时（毫秒）。取若干候选名的和。"""
    total = 0.0
    timers = getattr(engine, "timers", None)
    if timers is None:
        return None
    got = False
    for n in names:
        try:
            t = timers(n)
            # elapsed(reset=False) 返回自上次以来的累计毫秒
            val = t.elapsed(reset=False)
            if val is not None:
                total += float(val); got = True
        except Exception:
            continue
    return total if got else None


def parse_step_from_tag(tag):
    m = re.search(r"(\d+)$", str(tag or ""))
    return int(m.group(1)) if m else 0


def read_latest_checkpoint_tag(save_dir):
    latest_path = os.path.join(save_dir, "latest")
    if not os.path.exists(latest_path):
        return None
    with open(latest_path, "r", encoding="utf-8") as f:
        tag = f.read().strip()
    return tag or None


def read_last_jsonl_record(path):
    if not path or not os.path.exists(path):
        return None
    last = None
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                last = json.loads(line)
            except json.JSONDecodeError:
                continue
    return last


def find_resume_log_paths(log_dir, client_state, resume_step):
    """优先使用 checkpoint 记录的日志路径；旧 checkpoint 无记录时从 ds_logs 推断。"""
    log_files = client_state.get("log_files", {}) if isinstance(client_state, dict) else {}
    run_tag = client_state.get("run_tag") if isinstance(client_state, dict) else None
    step_log_path = log_files.get("step_log_path")
    interval_log_path = log_files.get("interval_log_path")
    summary_path = log_files.get("summary_path")

    if run_tag and step_log_path and interval_log_path:
        return run_tag, step_log_path, interval_log_path, summary_path or os.path.join(log_dir, f"summary_{run_tag}.json")

    candidates = {}
    for name in os.listdir(log_dir):
        if not name.endswith(".jsonl"):
            continue
        if name.startswith("steps_"):
            tag = name[len("steps_"):-len(".jsonl")]
            kind = "steps"
        elif name.startswith("metrics_"):
            tag = name[len("metrics_"):-len(".jsonl")]
            kind = "metrics"
        else:
            continue
        path = os.path.join(log_dir, name)
        rec = read_last_jsonl_record(path)
        last_step = int(rec.get("global_opt_step", -1)) if rec else -1
        item = candidates.setdefault(tag, {"run_tag": tag, "last_step": -1})
        item[kind] = path
        item["last_step"] = max(item["last_step"], last_step)

    usable = [v for v in candidates.values() if v["last_step"] >= resume_step]
    if usable:
        best = max(usable, key=lambda v: (v["last_step"], int("steps" in v), int("metrics" in v)))
        run_tag = best["run_tag"]
    elif candidates:
        best = max(candidates.values(), key=lambda v: v["last_step"])
        run_tag = best["run_tag"]
    else:
        run_tag = datetime.now().strftime("%Y%m%d_%H%M%S")

    return (
        run_tag,
        os.path.join(log_dir, f"steps_{run_tag}.jsonl"),
        os.path.join(log_dir, f"metrics_{run_tag}.jsonl"),
        os.path.join(log_dir, f"summary_{run_tag}.json"),
    )


class SkipSampler(torch.utils.data.Sampler):
    def __init__(self, sampler, skip_samples=0):
        self.sampler = sampler
        self.skip_samples = max(0, int(skip_samples))

    def __iter__(self):
        it = iter(self.sampler)
        for _ in range(self.skip_samples):
            try:
                next(it)
            except StopIteration:
                return
        yield from it

    def __len__(self):
        return max(0, len(self.sampler) - self.skip_samples)




def force_zero2_config(ds_config):
    """把传入的 ds_config 在内存中转换为 ZeRO-2 配置，避免误用 stage3_* 参数。"""
    zero = ds_config.setdefault("zero_optimization", {})
    old_stage = zero.get("stage", None)

    # 核心：强制使用 ZeRO-2。ZeRO-2 不切 params，只切 gradients 和 optimizer states。
    zero["stage"] = 2

    # stage3_* 只对参数分片 / 参数预取 / 参数驻留有效，ZeRO-2 下应删除，避免配置歧义。
    stage3_only_keys = [
        "stage3_prefetch_bucket_size",
        "stage3_param_persistence_threshold",
        "stage3_max_live_parameters",
        "stage3_max_reuse_distance",
        "stage3_gather_16bit_weights_on_model_save",
        "stage3_gather_fp16_weights_on_model_save",
        "sub_group_size",
        "offload_param",
    ]
    for key in stage3_only_keys:
        zero.pop(key, None)

    # ZeRO-2 常用通信/内存配置。已有配置优先保留。
    zero.setdefault("overlap_comm", True)
    zero.setdefault("contiguous_gradients", True)
    zero.setdefault("reduce_scatter", True)
    zero.setdefault("allgather_partitions", True)
    zero.setdefault("reduce_bucket_size", 5e7)
    zero.setdefault("allgather_bucket_size", 5e7)

    return old_stage


def register_orig_mod_prefix_load_compat(model):
    """兼容从 torch.compile(model) 保存的 checkpoint 恢复到未 compile 模型。"""
    target_keys = set(model.state_dict().keys())

    def strip_orig_mod_prefix(module, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        compiled_prefix = f"{prefix}_orig_mod."
        prefixed_keys = [k for k in list(state_dict.keys()) if k.startswith(compiled_prefix)]
        if not prefixed_keys:
            return

        # 当前模型本身如果也是 torch.compile 包装，则它期望的就是 _orig_mod.*，不要改。
        if any(k.startswith(compiled_prefix) for k in target_keys):
            return

        renamed = 0
        for key in prefixed_keys:
            new_key = prefix + key[len(compiled_prefix):]
            if new_key in target_keys and new_key not in state_dict:
                state_dict[new_key] = state_dict.pop(key)
                renamed += 1

        if renamed and is_main():
            log_main(f"检测到 torch.compile checkpoint 前缀 _orig_mod.，已兼容重命名 {renamed} 个权重键。")

    model.register_load_state_dict_pre_hook(strip_orig_mod_prefix)


def main():
    p = argparse.ArgumentParser(description="MiniMind Pretraining (DeepSpeed ZeRO-2)")
    # 模型结构（与 MiniMindConfig 对齐；按你 ~1B 配置给默认值）
    p.add_argument("--hidden_size", type=int, default=2048)
    p.add_argument("--num_hidden_layers", type=int, default=22)
    p.add_argument("--num_attention_heads", type=int, default=16)
    p.add_argument("--num_key_value_heads", type=int, default=4)
    p.add_argument("--max_seq_len", type=int, default=1024)
    p.add_argument("--use_moe", type=int, default=0, choices=[0, 1])
    # 数据 / tokenizer
    p.add_argument("--data_path", type=str, default="../dataset/pretrain_t2t.jsonl")
    p.add_argument("--tokenizer_path", type=str, default="../model")
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--epochs", type=int, default=1)
    # 日志
    p.add_argument("--log_dir", type=str, default="./ds_logs")
    p.add_argument("--log_interval", type=int, default=100, help="每多少 optimizer step 写一次 jsonl interval 指标")
    p.add_argument("--progress_interval", type=int, default=1,
                   help="每多少 optimizer step 在控制台打印一次进度；0 表示关闭")
    p.add_argument("--step_log_interval", type=int, default=1,
                   help="每多少 optimizer step 写一次 step 粒度 jsonl 日志；0 表示关闭")
    p.add_argument("--enable_ds_timer_print", action="store_true",
                   help="启用 DeepSpeed 自带 wall_clock_breakdown 控制台计时输出。默认关闭，只看本脚本日志。")
    p.add_argument("--ds_steps_per_print", type=int, default=100,
                   help="启用 DeepSpeed 计时输出后，每多少 optimizer step 打印一次 DeepSpeed 内部计时。")
    p.add_argument("--compile_model", action="store_true",
                   help="实验性：在 ZeRO-2 下启用 torch.compile(model)。默认关闭，建议先跑通 baseline 再开启。")
    p.add_argument("--compile_backend", type=str, default="inductor",
                   help="torch.compile backend，默认 inductor")
    p.add_argument("--compile_mode", type=str, default="",
                   help="torch.compile mode，例如 reduce-overhead；空字符串表示不传 mode")
    p.add_argument("--loss_chunk_size", type=int, default=256,
                   help="训练时按序列分块计算 lm_head + cross_entropy，降低 logits 峰值显存；0 表示关闭。")
    p.add_argument("--save_dir", type=str, default="./ds_checkpoints")
    p.add_argument("--save_interval", type=int, default=1000)
    # DeepSpeed 注入
    p.add_argument("--local_rank", type=int, default=-1)
    p = deepspeed.add_config_arguments(p)
    args = p.parse_args()

    deepspeed.init_distributed()
    local_rank = int(os.environ.get("LOCAL_RANK", args.local_rank if args.local_rank >= 0 else 0))
    torch.cuda.set_device(local_rank)
    setup_seed(42 + (torch.distributed.get_rank() if torch.distributed.is_initialized() else 0))
    world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1

    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.save_dir, exist_ok=True)

    # 读取 ds_config，并在内存中强制转换为 ZeRO-2。
    # 这样即使 ds_config.json 里仍然写着 stage=3，本脚本也会按 ZeRO-2 运行。
    with open(args.deepspeed_config, "r") as f:
        ds_config = json.load(f)
    old_zero_stage = force_zero2_config(ds_config)
    if old_zero_stage != 2:
        log_main(f"检测到 ds_config zero stage={old_zero_stage}，已在内存中转换为 ZeRO-2。")
    else:
        log_main("检测到 ds_config 已是 ZeRO-2。")

    # 默认关闭 DeepSpeed 自带计时输出，避免 wall_clock_breakdown 在控制台刷屏。
    # 如果需要 DeepSpeed 内部 fwd/bwd/allreduce 计时，启动时加 --enable_ds_timer_print。
    if args.enable_ds_timer_print:
        ds_config["wall_clock_breakdown"] = True
        ds_config["steps_per_print"] = max(1, int(args.ds_steps_per_print))
        log_main(f"已启用 DeepSpeed 内部计时输出：steps_per_print={ds_config['steps_per_print']}。")
    else:
        if ds_config.get("wall_clock_breakdown", False):
            log_main("检测到 ds_config 中 wall_clock_breakdown=true；已在内存中关闭，以避免 DeepSpeed 计时日志刷屏。")
        ds_config["wall_clock_breakdown"] = False
        # 同时把 DeepSpeed 普通 progress report 的间隔调大，控制台只保留本脚本的 progress 日志。
        ds_config["steps_per_print"] = int(1e12)

    # ====== 1) 构造模型：ZeRO-2 不切分参数，不需要 deepspeed.zero.Init ======
    lm_config = MiniMindConfig(
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_hidden_layers,
        num_attention_heads=args.num_attention_heads,
        num_key_value_heads=args.num_key_value_heads,
        max_seq_len=args.max_seq_len,
        use_moe=bool(args.use_moe),
    )
    model = MiniMindModel(lm_config)

    if args.compile_model:
        compile_kwargs = {"backend": args.compile_backend}
        if args.compile_mode:
            compile_kwargs["mode"] = args.compile_mode
        log_main(f"实验性启用 torch.compile(model), kwargs={compile_kwargs}")
        model = torch.compile(model, **compile_kwargs)

    register_orig_mod_prefix_load_compat(model)

    n_params = count_params(model)
    log_main(f"Model params: {n_params/1e6:.2f}M  | world_size={world_size}")
    if args.loss_chunk_size > 0:
        log_main(f"训练 loss 启用分块计算：loss_chunk_size={args.loss_chunk_size}")

    # ====== 2) tokenizer & dataset ======
    tokenizer = None
    if AutoTokenizer is not None and os.path.exists(args.tokenizer_path):
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)
    train_ds = PretrainDataset(args.data_path, tokenizer, max_length=args.max_seq_len)
    sampler = DistributedSampler(train_ds, num_replicas=world_size,
                                 rank=torch.distributed.get_rank(), shuffle=True, drop_last=True)
    micro_bs = ds_config.get("train_micro_batch_size_per_gpu", 4)

    # 动态计算全局优化器步数
    micro_bs = ds_config.get("train_micro_batch_size_per_gpu", 4)
    grad_accum = ds_config.get("gradient_accumulation_steps", 1)
    global_batch = micro_bs * grad_accum * world_size
    samples_per_epoch = len(sampler) * world_size
    steps_per_epoch = samples_per_epoch // global_batch
    total_num_steps = steps_per_epoch * args.epochs 
    
    if "scheduler" in ds_config and "params" in ds_config["scheduler"]:
        sch = ds_config["scheduler"]["params"]
        sch["total_num_steps"] = total_num_steps
        print(f'优化器总步数推导为: {total_num_steps}')
    log_main(f"自动推导: samples/epoch={samples_per_epoch}, global_batch={global_batch}, "
         f"steps/epoch={steps_per_epoch}, total_num_steps={total_num_steps}, "
         f"warmup={ds_config.get('scheduler',{}).get('params',{}).get('warmup_num_steps')}")

    # ====== 3) deepspeed.initialize ======
    model_engine, optimizer, _, lr_scheduler = deepspeed.initialize(
        model=model, model_parameters=model.parameters(), config=ds_config,
    )
    grad_accum = model_engine.gradient_accumulation_steps()
    device = model_engine.device

    # ====== 3.1) 自动从 save_dir/latest 指向的 DeepSpeed checkpoint 恢复 ======
    latest_tag = read_latest_checkpoint_tag(args.save_dir)
    resumed = False
    resume_step = 0
    resume_micro_step = 0
    checkpoint_client_state = {}
    if latest_tag:
        load_path, checkpoint_client_state = model_engine.load_checkpoint(args.save_dir, tag=latest_tag)
        if load_path is None:
            raise RuntimeError(f"无法从 DeepSpeed checkpoint 恢复：save_dir={args.save_dir}, tag={latest_tag}")
        checkpoint_client_state = checkpoint_client_state or {}
        resume_step = int(checkpoint_client_state.get("step") or parse_step_from_tag(latest_tag))
        resume_micro_step = int(checkpoint_client_state.get("micro_step") or (resume_step * grad_accum))
        resumed = resume_step > 0
        log_main(f"已从 checkpoint 恢复：{load_path} | tag={latest_tag} | global_step={resume_step}")
    else:
        log_main(f"未发现 {os.path.join(args.save_dir, 'latest')}，将从头开始训练。")

    # 每个 optimizer step 的全局 token 数 = micro_bs * seq_len * world_size * grad_accum
    tokens_per_opt_step = micro_bs * args.max_seq_len * world_size * grad_accum
    # 6N + 12*L*H*Q*T
    L, H = args.num_hidden_layers, args.num_attention_heads
    Q = args.hidden_size // args.num_attention_heads
    flops_per_token = 6 * n_params + 12 * L * H * Q * args.max_seq_len

    has_breakdown = bool(ds_config.get("wall_clock_breakdown", False))
    if is_main() and not has_breakdown:
        log_main("提示：已关闭 DeepSpeed wall_clock_breakdown，通信时间/重叠率将记为 null；"
                 "如需 DeepSpeed 内部计时，启动时加 --enable_ds_timer_print。")

    # ====== 4) 日志文件 ======
    if resumed:
        run_tag, step_log_path, interval_log_path, summary_path = find_resume_log_paths(
            args.log_dir, checkpoint_client_state, resume_step
        )
    else:
        run_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
        interval_log_path = os.path.join(args.log_dir, f"metrics_{run_tag}.jsonl")
        step_log_path = os.path.join(args.log_dir, f"steps_{run_tag}.jsonl")
        summary_path = os.path.join(args.log_dir, f"summary_{run_tag}.json")

    if is_main():
        if args.step_log_interval > 0:
            mode_desc = "追加" if resumed and os.path.exists(step_log_path) else "写入"
            log_main(f"step 粒度日志: {step_log_path}  | {mode_desc} | 每 {args.step_log_interval} 个 optimizer step 写一次")
        else:
            log_main("step 粒度日志已关闭：--step_log_interval=0")
        mode_desc = "追加" if resumed and os.path.exists(interval_log_path) else "写入"
        log_main(f"interval 粒度日志: {interval_log_path}  | {mode_desc} | 每 {args.log_interval} 个 optimizer step 写一次")

    # ====== 5) 训练循环（标准 DeepSpeed 范式）======
    started_at = datetime.now()
    t_end_to_end_0 = time.time()
    t_compute_total = 0.0

    global_opt_step = resume_step          # 真实 optimizer step 计数
    micro_step = resume_micro_step
    global_tokens_seen = resume_step * tokens_per_opt_step
    resume_global_tokens_seen = global_tokens_seen

    # interval 累计器
    iv_step_times = []           # 每个 optimizer step 的耗时
    iv_loss_sum, iv_loss_cnt = 0.0, 0
    iv_comm_ms_sum = 0.0
    iv_comm_has = False

    # 全局累计器
    g_loss_sum, g_loss_cnt = 0.0, 0
    g_step_time_sum = 0.0
    g_comm_ms_sum = 0.0
    g_comm_has = False

    def flush_interval():
        nonlocal iv_step_times, iv_loss_sum, iv_loss_cnt, iv_comm_ms_sum, iv_comm_has
        if not iv_step_times:
            return
        # 该 interval 内：每个 opt step 的最大耗时 / 平均通信
        step_time_max = max(iv_step_times)
        n_steps = len(iv_step_times)
        tok_per_step = tokens_per_opt_step
        # 用 interval 平均 step time 估吞吐与 MFU（更稳）
        avg_step_time = sum(iv_step_times) / n_steps
        tps = tok_per_step / avg_step_time
        achieved_tflops = flops_per_token * tps / 1e12
        mfu = 100.0 * (flops_per_token * tps) / (PEAK_TFLOPS_4090 * world_size)

        comm_per_step_s = None
        overlap_ratio = None
        if iv_comm_has:
            comm_per_step_s = (iv_comm_ms_sum / n_steps) / 1e3
            # 重叠率近似：1 - 暴露通信占 step 的比例（>=0）
            overlap_ratio = max(0.0, 1.0 - comm_per_step_s / avg_step_time)

        peak_max_gb = torch.cuda.max_memory_allocated() / 1e9
        # 跨 rank 求和/取最大
        t_max = torch.tensor(peak_max_gb, device=device)
        t_sum = torch.tensor(peak_max_gb, device=device)
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(t_max, op=torch.distributed.ReduceOp.MAX)
            torch.distributed.all_reduce(t_sum, op=torch.distributed.ReduceOp.SUM)

        rec = {
            "global_opt_step": global_opt_step,
            "loss": round(iv_loss_sum / max(iv_loss_cnt, 1), 5),
            "learning_rate": get_current_lr(optimizer, lr_scheduler),
            "interval_global_tokens_per_step": tok_per_step,
            "interval_global_step_time_max_s": round(step_time_max, 5),
            "interval_achieved_tflops": round(achieved_tflops, 2),
            "interval_achieved_mfu": round(mfu, 2),
            "interval_communication_time_per_step_s_approx":
                (round(comm_per_step_s, 6) if comm_per_step_s is not None else None),
            "interval_communication_compute_overlap_ratio_approx":
                (round(overlap_ratio, 4) if overlap_ratio is not None else None),
            "peak_memory_max_GB": round(float(t_max.item()), 3),
            "peak_memory_sum_GB": round(float(t_sum.item()), 3),
            "interval_global_tokens_seen": global_tokens_seen,
        }
        if is_main():
            with open(interval_log_path, "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log_main(f"step {global_opt_step} | loss {rec['loss']} | mfu {rec['interval_achieved_mfu']}% "
                     f"| tps {tok_per_step/avg_step_time:,.0f} | peak {rec['peak_memory_max_GB']}GB")
        # 重置 interval 累计器
        iv_step_times = []
        iv_loss_sum, iv_loss_cnt = 0.0, 0
        iv_comm_ms_sum, iv_comm_has = 0.0, False

    start_epoch = min(resume_step // max(steps_per_epoch, 1), args.epochs)
    resume_epoch_opt_step = resume_step % max(steps_per_epoch, 1)
    if resumed and is_main():
        log_main(f"续训位置：epoch={start_epoch + 1}/{args.epochs}, "
                 f"epoch_opt_step={resume_epoch_opt_step}/{steps_per_epoch}")

    model_engine.train()
    for epoch in range(start_epoch, args.epochs):
        sampler.set_epoch(epoch)
        epoch_opt_step = resume_epoch_opt_step if epoch == start_epoch else 0
        skip_rank_samples = epoch_opt_step * grad_accum * micro_bs if epoch == start_epoch else 0
        epoch_sampler = SkipSampler(sampler, skip_rank_samples) if skip_rank_samples > 0 else sampler
        loader = DataLoader(train_ds, batch_size=micro_bs, sampler=epoch_sampler,
                            num_workers=args.num_workers, pin_memory=True, drop_last=True)
        if skip_rank_samples > 0:
            log_main(f"本 epoch 跳过已完成样本：rank_local_samples={skip_rank_samples}, "
                     f"micro_batches={epoch_opt_step * grad_accum}")
        t_step_0 = time.time()

        for input_ids, labels in loader:
            input_ids = input_ids.to(device)
            labels = labels.to(device)

            res = model_engine(input_ids, labels=labels, loss_chunk_size=args.loss_chunk_size)
            loss = res.loss + (res.aux_loss if getattr(res, "aux_loss", None) is not None else 0.0)

            model_engine.backward(loss)          # 累积/缩放/reduce 由引擎处理
            is_update_step = model_engine.is_gradient_accumulation_boundary()
            model_engine.step()                  # 仅在累积边界真正更新

            micro_step += 1
            loss_val = loss.item()
            g_loss_sum += loss_val; g_loss_cnt += 1
            iv_loss_sum += loss_val; iv_loss_cnt += 1

            # 只在真正的 optimizer step 边界统计 step 级指标
            if is_update_step:
                torch.cuda.synchronize()
                step_time = time.time() - t_step_0
                t_step_0 = time.time()

                global_opt_step += 1
                epoch_opt_step += 1
                global_tokens_seen += tokens_per_opt_step
                iv_step_times.append(step_time)
                g_step_time_sum += step_time
                t_compute_total += step_time

                # 当前 optimizer step 粒度指标
                cur_tps = tokens_per_opt_step / max(step_time, 1e-9)
                cur_mfu = 100.0 * (flops_per_token * cur_tps) / (PEAK_TFLOPS_4090 * world_size)

                # 本次进程生命周期内的平均指标；global_opt_step 仍保持训练全局进度。
                session_opt_steps = max(global_opt_step - resume_step, 1)
                session_tokens_seen = max(global_tokens_seen - resume_global_tokens_seen, 0)
                avg_step_time = g_step_time_sum / session_opt_steps
                avg_tps = session_tokens_seen / max(g_step_time_sum, 1e-9)
                avg_mfu = 100.0 * (flops_per_token * avg_tps) / (PEAK_TFLOPS_4090 * world_size)

                # 进度与 ETA
                progress = 100.0 * global_opt_step / max(total_num_steps, 1)
                remain_steps = max(total_num_steps - global_opt_step, 0)
                eta_s = avg_step_time * remain_steps
                elapsed_s = time.time() - t_end_to_end_0

                # rank0 本地显存。精确跨 rank max/sum 仍保留在 flush_interval() 中。
                rank_mem_gb = torch.cuda.max_memory_allocated(device) / 1e9
                rank_reserved_gb = torch.cuda.max_memory_reserved(device) / 1e9

                lr = get_current_lr(optimizer, lr_scheduler)
                avg_loss = g_loss_sum / max(g_loss_cnt, 1)

                comm_ms = None
                comm_per_step_s = None
                overlap_ratio = None
                if has_breakdown:
                    comm_ms = get_ds_timer_ms(
                        model_engine,
                        ["comms", "reduce_grads", "allreduce", "reduce_scatter", "step"])
                    if comm_ms is not None:
                        iv_comm_ms_sum += comm_ms; iv_comm_has = True
                        g_comm_ms_sum += comm_ms; g_comm_has = True
                        comm_per_step_s = comm_ms / 1e3
                        overlap_ratio = max(0.0, 1.0 - comm_per_step_s / max(step_time, 1e-9))

                # step 粒度日志：每个真实 optimizer step 写一行 JSONL，便于训练中断后做曲线分析。
                step_rec = {
                    "type": "optimizer_step",
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "run_tag": run_tag,
                    "epoch": epoch + 1,
                    "epochs": args.epochs,
                    "epoch_opt_step": epoch_opt_step,
                    "steps_per_epoch": steps_per_epoch,
                    "global_opt_step": global_opt_step,
                    "total_num_steps": total_num_steps,
                    "progress_percent": round(progress, 4),
                    "micro_step": micro_step,
                    "loss": round(loss_val, 6),
                    "avg_loss": round(avg_loss, 6),
                    "learning_rate": lr,
                    "step_time_s": round(step_time, 6),
                    "avg_step_time_s": round(avg_step_time, 6),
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
                    "communication_time_per_step_s_approx": (
                        round(comm_per_step_s, 6) if comm_per_step_s is not None else None
                    ),
                    "communication_compute_overlap_ratio_approx": (
                        round(overlap_ratio, 4) if overlap_ratio is not None else None
                    ),
                }

                if is_main() and args.step_log_interval > 0:
                    if (
                        global_opt_step == 1
                        or global_opt_step % args.step_log_interval == 0
                        or global_opt_step == total_num_steps
                    ):
                        with open(step_log_path, "a") as f:
                            f.write(json.dumps(step_rec, ensure_ascii=False) + "\n")

                if is_main() and args.progress_interval > 0:
                    if (
                        global_opt_step == 1
                        or global_opt_step % args.progress_interval == 0
                        or global_opt_step == total_num_steps
                    ):
                        lr_str = f"{lr:.3e}" if lr is not None else "N/A"
                        log_main(
                            f"[train] "
                            f"epoch {epoch + 1}/{args.epochs} "
                            f"epoch_step {epoch_opt_step}/{steps_per_epoch} | "
                            f"global_step {global_opt_step}/{total_num_steps} "
                            f"({progress:.2f}%) | "
                            f"micro_step {micro_step} | "
                            f"loss {loss_val:.4f} "
                            f"avg_loss {avg_loss:.4f} | "
                            f"lr {lr_str} | "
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

                if global_opt_step % args.log_interval == 0:
                    flush_interval()

                if global_opt_step % args.save_interval == 0:
                    model_engine.save_checkpoint(args.save_dir, tag=f"step{global_opt_step}",
                                                 client_state={
                                                     "step": global_opt_step,
                                                     "micro_step": micro_step,
                                                     "run_tag": run_tag,
                                                     "log_files": {
                                                         "step_log_path": step_log_path if args.step_log_interval > 0 else None,
                                                         "interval_log_path": interval_log_path,
                                                         "summary_path": summary_path,
                                                     },
                                                 })


    # 收尾：flush 剩余 interval
    flush_interval()

    # 保存最终 bf16 权重。ZeRO-2 下参数未分片，不需要 stage3_gather_16bit_weights_on_model_save。
    try:
        model_engine.save_16bit_model(args.save_dir, "minimind_final_bf16.bin")
    except Exception as e:
        log_main(f"save_16bit_model 跳过：{e}")

    finished_at = datetime.now()
    end_to_end_s = time.time() - t_end_to_end_0

    # ====== 6) summary 汇总文件 ======
    if is_main():
        peak_max_gb = torch.cuda.max_memory_allocated() / 1e9
        t_max = torch.tensor(peak_max_gb, device=device)
        t_sum = torch.tensor(peak_max_gb, device=device)
    else:
        peak_max_gb = torch.cuda.max_memory_allocated() / 1e9
        t_max = torch.tensor(peak_max_gb, device=device)
        t_sum = torch.tensor(peak_max_gb, device=device)
    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(t_max, op=torch.distributed.ReduceOp.MAX)
        torch.distributed.all_reduce(t_sum, op=torch.distributed.ReduceOp.SUM)

    if is_main():
        session_opt_steps = max(global_opt_step - resume_step, 1)
        session_tokens_seen = max(global_tokens_seen - resume_global_tokens_seen, 0)
        avg_step_time = g_step_time_sum / session_opt_steps
        global_tps = session_tokens_seen / max(g_step_time_sum, 1e-9)
        global_achieved_tflops = flops_per_token * global_tps / 1e12
        global_mfu = 100.0 * (flops_per_token * global_tps) / (PEAK_TFLOPS_4090 * world_size)
        global_comm_per_step_s = (g_comm_ms_sum / session_opt_steps) / 1e3 if g_comm_has else None
        global_overlap = (max(0.0, 1.0 - global_comm_per_step_s / avg_step_time)
                          if global_comm_per_step_s is not None else None)

        summary = {
            "run_tag": run_tag,
            "log_files": {
                "step_log_path": step_log_path if args.step_log_interval > 0 else None,
                "interval_log_path": interval_log_path,
                "summary_path": summary_path,
            },
            "started_at": started_at.strftime("%Y-%m-%d %H:%M:%S"),
            "finished_at": finished_at.strftime("%Y-%m-%d %H:%M:%S"),
            "model_config": {
                "params_M": round(n_params / 1e6, 2),
                "hidden_size": args.hidden_size,
                "num_hidden_layers": args.num_hidden_layers,
                "num_attention_heads": args.num_attention_heads,
                "num_key_value_heads": args.num_key_value_heads,
                "max_seq_len": args.max_seq_len,
                "use_moe": bool(args.use_moe),
            },
            "train_config": {
                "world_size": world_size,
                "train_micro_batch_size_per_gpu": micro_bs,
                "gradient_accumulation_steps": grad_accum,
                "global_batch_tokens_per_opt_step": tokens_per_opt_step,
                "epochs": args.epochs,
                "resumed": resumed,
                "resume_tag": latest_tag,
                "resume_step": resume_step,
                "zero_stage": ds_config.get("zero_optimization", {}).get("stage"),
                "bf16": ds_config.get("bf16", {}).get("enabled"),
                "optimizer": ds_config.get("optimizer", {}).get("type"),
                "peak_lr": ds_config.get("optimizer", {}).get("params", {}).get("lr"),
                "data_path": args.data_path,
                "loss_chunk_size": args.loss_chunk_size,
                "peak_tflops_for_mfu": PEAK_TFLOPS_4090 / 1e12,
            },
            "global_metrics": {
                "total_opt_steps": global_opt_step,
                "total_global_tokens_seen": global_tokens_seen,
                "session_opt_steps": max(global_opt_step - resume_step, 0),
                "session_global_tokens_seen": session_tokens_seen,
                "session_train_compute_time_s": round(g_step_time_sum, 2),
                "total_end_to_end_time_s": round(end_to_end_s, 2),
                "total_end_to_end_time_hour": round(end_to_end_s / 3600, 4),
                "avg_global_loss": round(g_loss_sum / max(g_loss_cnt, 1), 5),
                "avg_global_step_time_s": round(avg_step_time, 5),
                "avg_global_tokens_per_second": round(global_tps, 1),
                "avg_global_achieved_tflops": round(global_achieved_tflops, 2),
                "avg_global_mfu_percent": round(global_mfu, 2),
                "avg_global_communication_time_per_step_s_approx":
                    (round(global_comm_per_step_s, 6) if global_comm_per_step_s is not None else None),
                "avg_global_communication_compute_overlap_ratio_approx":
                    (round(global_overlap, 4) if global_overlap is not None else None),
                "peak_memory_max_GB": round(float(t_max.item()), 3),
                "peak_memory_sum_GB": round(float(t_sum.item()), 3),
            },
        }
        with open(summary_path, "w") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        if args.step_log_interval > 0:
            log_main(f"训练完成。step 日志: {step_log_path}")
        log_main(f"训练完成。interval 日志: {interval_log_path}")
        log_main(f"汇总文件: {summary_path}")
        log_main(f"全局 MFU: {global_mfu:.2f}% | 端到端: {end_to_end_s/3600:.2f}h")

    if torch.distributed.is_initialized():
        torch.distributed.barrier()


if __name__ == "__main__":
    main()
