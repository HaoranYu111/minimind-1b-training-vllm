"""模块级性能剖析工具。

通过给指定类型的子模块注册 forward hook，用 torch.profiler 的 record_function
打上标签，从而把底层算子耗时聚合到「attention / rmsnorm / swiglu / moe」等模块名下，
最后在控制台打印各模块占总耗时的比例。

设计要点：
- 不修改任何模块的 forward 代码，纯靠 hook 注入标签，可随时摘除。
- 用每个模块自带的一个栈来保存 record_function 上下文，支持重入与嵌套。
- RMSNorm 在 Attention 内部也会被调用（q_norm / k_norm），因此 attention 的
  标签区间会「包住」这部分 rmsnorm 时间。打印时会同时给出两种视角并加以说明。
"""

import torch
from torch.profiler import profile, record_function, ProfilerActivity


# 模块类名 -> 展示标签。按需扩展。
DEFAULT_LABEL_MAP = {
    "Attention": "attention",
    "RMSNorm": "rmsnorm",
    "FeedForward": "swiglu",
    "MOEFeedForward": "moe",
}

_LABEL_PREFIX = "MOD::"


def _make_pre_hook(label):
    def pre_hook(module, inp):
        if not hasattr(module, "_prof_ctx_stack"):
            module._prof_ctx_stack = []
        ctx = record_function(_LABEL_PREFIX + label)
        ctx.__enter__()
        module._prof_ctx_stack.append(ctx)
    return pre_hook


def _make_post_hook(label):
    def post_hook(module, inp, out):
        stack = getattr(module, "_prof_ctx_stack", None)
        if stack:
            ctx = stack.pop()
            ctx.__exit__(None, None, None)
    return post_hook


def attach_module_labels(model, label_map=None):
    """给 model 中匹配 label_map 的所有子模块挂上 record_function 标签。

    返回 handles 列表，训练结束后可调用 remove_labels(handles) 摘除。
    """
    label_map = label_map or DEFAULT_LABEL_MAP
    handles = []
    for module in model.modules():
        cls_name = type(module).__name__
        if cls_name in label_map:
            label = label_map[cls_name]
            handles.append(module.register_forward_pre_hook(_make_pre_hook(label)))
            handles.append(module.register_forward_hook(_make_post_hook(label)))
    return handles


def remove_labels(handles):
    for h in handles:
        h.remove()


def build_profiler(use_cuda=True, with_stack=False):
    """构造一个 torch.profiler。acc_events=True 以跨多个 step 累积事件。"""
    activities = [ProfilerActivity.CPU]
    if use_cuda and torch.cuda.is_available():
        activities.append(ProfilerActivity.CUDA)
    return profile(
        activities=activities,
        record_shapes=False,
        with_stack=with_stack,
        acc_events=True,  # 跨 cycle 累积，否则只保留最后一个 cycle
    )


def _self_time(e, has_cuda):
    """取事件的'自身时间'（不含子区间），用于互斥归因。"""
    if has_cuda:
        for attr in ("self_device_time_total", "self_cuda_time_total"):
            v = getattr(e, attr, None)
            if v is not None:
                return float(v)
        return 0.0
    return float(getattr(e, "self_cpu_time_total", 0.0))


def summarize(prof, use_cuda=True, logger=print):
    """按模块标签聚合并打印耗时占比（互斥归因）。

    用 self time（自身时间，不含内层标签区间）做归因，使各模块互不重叠：
    - attention 的 self time 已自动排除其内部 q_norm/k_norm（rmsnorm）的时间；
    - '其它' = 全部 GPU 执行时间 − 三类模块 self time 之和，
      代表不属于 attention/swiglu/rmsnorm 的所有 GPU 时间（embedding、lm_head、
      cross-entropy、各类逐元素算子等），与其他三项无时间重叠。
    优先用 CUDA self time，无 GPU 时退回 CPU self time。
    """
    has_cuda = use_cuda and torch.cuda.is_available()

    events = prof.key_averages()

    # 1) 各标签模块的 self time（互斥）
    merged = {}
    for e in events:
        if e.key.startswith(_LABEL_PREFIX):
            label = e.key[len(_LABEL_PREFIX):]
            merged[label] = merged.get(label, 0.0) + _self_time(e, has_cuda)

    if not merged:
        logger("[Profiler] 未捕获到任何模块标签，请确认已调用 attach_module_labels。")
        return

    # 2) 全部 GPU 执行时间 = 所有事件 self time 之和
    #    （self time 互不重叠，逐事件相加即为总执行时间，不会重复计数）
    grand_total = sum(_self_time(e, has_cuda) for e in events)

    # 3) '其它' = 总时间 − 三类模块 self time 之和（保证非负）
    labeled_sum = sum(merged.values())
    other = max(grand_total - labeled_sum, 0.0)

    rows = sorted(merged.items(), key=lambda kv: kv[1], reverse=True)
    rows.append(("其它", other))

    unit = "CUDA" if has_cuda else "CPU"

    logger("=" * 56)
    logger(f"[Profiler] 各模块耗时占比（基于 {unit} self time，互斥归因）")
    logger("-" * 56)
    logger(f"{'module':<14}{'time(ms)':>14}{'share':>12}")
    logger("-" * 56)
    for label, t in rows:
        share = 100.0 * t / grand_total if grand_total > 0 else 0.0
        logger(f"{label:<14}{t/1000.0:>14.3f}{share:>11.1f}%")
    logger("-" * 56)
    logger(f"{'total':<14}{grand_total/1000.0:>14.3f}{100.0:>11.1f}%")
    logger("=" * 56)
    logger("注：采用 self time（自身时间）互斥归因，各项互不重叠，")
    logger("    四项之和 = 总 GPU 执行时间（100%）。'其它'为不属于这三类")
    logger("    模块的全部 GPU 时间（embedding、lm_head、cross-entropy 等）。")
