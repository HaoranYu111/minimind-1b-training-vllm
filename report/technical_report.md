# MiniMind 1B 预训练、LoRA SFT 与 vLLM 推理优化技术报告

> 本报告记录 MiniMind 风格 Causal LM 从预训练、LoRA SFT 到 vLLM 服务化推理的完整工程链路。当前版本已填入本地训练日志、质量评测和压测日志中可确认的数据，并补充主要曲线图；末尾保留后续可选实验方向。

## 摘要

本项目以 MiniMind 风格 Llama-like Causal LM 为基础，将原小规模模型扩展到约 1.13B 参数，并完成了三阶段工程实践：

1. **预训练阶段**：基于 DeepSpeed ZeRO-2 在双 RTX 4090 上进行 BF16 分布式预训练，模型规模约 1.12B，最终导出 `minimind_final_bf16.bin` 主权重。训练日志显示，续训 session 的平均 step time 为 7.29s，平均吞吐为 17.98K tokens/s，平均 MFU 为 39.5%。
2. **SFT 阶段**：基于预训练主权重进行 LoRA SFT，仅训练约 13.67M LoRA 参数，并通过冻结主权重 BF16 存储降低显存占用。最终配置为 `batch_size=8`、`gradient_accumulation_steps=2`、不开启 activation checkpointing，平均 step time 为 0.853s，平均吞吐为 38.43K tokens/s，平均 MFU 为 85.38%。
3. **推理阶段**：将 LoRA 合并后的 SFT 模型转换为 HuggingFace/safetensors 目录，并编写 vLLM custom model adapter 适配自定义结构。离线 batch benchmark 中 vLLM 达到 1.57K output tokens/s，相比原生 PyTorch 逐 token baseline 的 76.84 tokens/s 提升约 20.47x；server streaming 压测中，单卡 4090、64 并发达到 9.79K output tokens/s、84.22 req/s，TTFT p95 为 179.9ms。

需要强调的是，vLLM 与 PyTorch 的 `20.47x` 是离线 batch benchmark 与原生逐 token baseline 的对比；server streaming 的 9.79K output tokens/s 是服务化并发场景指标，不与 PyTorch 单请求 baseline 直接计算倍率。

## 1. 项目目标与整体架构

### 1.1 目标

本项目目标不是单纯训练一个小模型，而是完整打通一条可复现实验链路：

- 从 MiniMind 风格小模型扩展到 1B 级 Causal LM。
- 建立可记录 step、interval、summary 指标的分布式预训练流程。
- 在显存约束下完成 LoRA SFT，并系统分析 batch size、activation checkpointing、冻结主权重精度等配置对吞吐和显存的影响。
- 将自定义 PyTorch 模型接入 vLLM，完成结构适配、权重转换、一致性验证和线上 streaming 压测。

### 1.2 模型结构

模型主体位于 `model/model_minimind.py`，核心结构包括：

- Decoder-only Transformer。
- RMSNorm。
- RoPE，`rope_theta=1e6`。
- GQA，`num_attention_heads=16`，`num_key_value_heads=4`。
- SwiGLU FeedForward。
- 可选 MoE，本次实验未启用。
- tied embedding / lm_head。

本次 1B 配置如下：

| 项目 | 配置 |
|---|---:|
| hidden size | 2048 |
| layers | 22 |
| attention heads | 16 |
| KV heads | 4 |
| max sequence length | 1024 |
| vocab size | 6400 |
| pretrain params | 1117.62M |
| SFT merged params | 约 1130M |

模型结构图如下：

![模型结构图](technical_report_figures/model_architecture.png)

## 2. 预训练阶段

### 2.1 训练配置

预训练入口为 `deepspeed/train_pretrain_deepspeed_zero2_logged.py`，DeepSpeed 配置为 `deepspeed/ds_config.json`。本次训练使用 ZeRO-2，而不是 ZeRO-3，原因是模型和 optimizer state 在双 4090 上可以通过 ZeRO-2 容纳，同时 ZeRO-2 的参数 all-gather 开销更低，工程复杂度也更可控。

关键训练配置如下：

| 项目 | 值 |
|---|---:|
| world size | 2 |
| GPU | RTX 4090 |
| precision | BF16 |
| ZeRO stage | 2 |
| micro batch size / GPU | 8 |
| gradient accumulation steps | 8 |
| global tokens / optimizer step | 131072 |
| max sequence length | 1024 |
| optimizer | AdamW |
| peak learning rate | 3e-4 |
| scheduler | WarmupCosineLR |
| gradient clipping | 1.0 |
| loss chunk size | 256 |
| resume tag | step50000 |

启动命令示例：

```bash
cd deepspeed
NCCL_P2P_DISABLE=1 deepspeed --num_gpus 2 train_pretrain_deepspeed_zero2_logged.py \
  --deepspeed --deepspeed_config ds_config.json \
  --data_path ../dataset/pretrain_t2t.jsonl
```

### 2.2 日志与指标体系

预训练脚本输出三类日志：

- `steps_*.jsonl`：逐 optimizer step 日志。
- `metrics_*.jsonl`：interval 聚合日志。
- `summary_*.json`：训练结束 summary。

核心统计口径：

```text
tokens_per_opt_step = micro_bs * max_seq_len * world_size * grad_accum
```

本次配置下：

```text
8 * 1024 * 2 * 8 = 131072 tokens / optimizer step
```

MFU 统计以 RTX 4090 BF16 峰值 `165.2 TFLOPS` 为分母。报告中的 MFU 用于同一硬件、同一统计脚本下的相对比较，不应直接与其他硬件或其他 FLOPs 口径混用。

### 2.3 预训练结果

根据 `deepspeed/ds_logs/summary_20260611_093527.json`：

| 指标 | 数值 |
|---|---:|
| total optimizer steps | 66162 |
| total global tokens seen | 8.672B |
| session optimizer steps | 66162 |
| session global tokens seen | 2.118B |
| session train compute time | 126.44 h |
| average loss | 1.40017 |
| average step time | 7.291s |
| average tokens/s | 17.98K |
| average achieved TFLOPS | 130.5 |
| average MFU | 39.5% |
| peak memory / GPU | 24.274 GB |
| peak memory sum | 48.547 GB |

最后 interval 日志显示，训练末尾 MFU 基本稳定在 39% 左右：

| global step | loss | LR | step time | MFU |
|---:|---:|---:|---:|---:|
| 65800 | 1.38076 | 3.002e-5 | 7.386s | 39.53% |
| 65900 | 1.38927 | 3.001e-5 | 7.355s | 39.60% |
| 66000 | 1.38548 | 3.000e-5 | 7.379s | 39.39% |
| 66162 | 1.37233 | 3.000e-5 | 7.457s | 39.31% |

基于 `deepspeed/ds_logs/metrics_20260611_093527.jsonl` 绘制以下曲线：

- `loss vs step`
- `learning_rate vs step`
- `tokens/s vs step`
- `MFU vs step`
- `peak_memory_max_GB vs step`

![预训练 loss 曲线](pretrain_sft_metric_plots/pretrain_ema_loss.png)
![预训练 learning rate 曲线](pretrain_sft_metric_plots/pretrain_learning_rate.png)
![预训练吞吐曲线](pretrain_sft_metric_plots/pretrain_interval_tokens_per_second.png)
![预训练 MFU 曲线](pretrain_sft_metric_plots/pretrain_interval_mfu.png)
![预训练显存曲线](pretrain_sft_metric_plots/pretrain_peak_memory.png)

### 2.4 显存瓶颈与 loss chunking

预训练中曾在 resume checkpoint 后开启 `torch.compile` 遇到 OOM。OOM 点对应 logits 张量：

```text
[micro_batch, max_seq_len, vocab_size] = [8, 1024, 6400]
```

BF16 下该张量约为：

```text
8 * 1024 * 6400 * 2 bytes = 100 MiB
```

由于训练到后期显存已经接近打满，checkpoint 恢复、DeepSpeed 状态加载、Inductor 编译缓存和 allocator 分配时序变化，使得这类额外连续分配触发 OOM。

最终采用的补救方案是将训练阶段的 `lm_head + cross_entropy` 按序列维度分块计算。设置：

```bash
--loss_chunk_size 256
```

后，单次 logits 峰值从：

```text
[8, 1024, 6400] ~= 100 MiB
```

降低为：

```text
[8, 256, 6400] ~= 25 MiB
```

该方案保持 batch size、sequence length、optimizer step token 数不变，loss 在数学上等价，只改变浮点累加顺序。相比降低 micro batch 或关闭 `torch.compile`，它对训练口径和吞吐的破坏更小。

### 2.5 预训练产物

最终主权重：

```text
deepspeed/ds_checkpoints/minimind_final_bf16.bin
```

该文件由 DeepSpeed 训练脚本结束时通过 `save_16bit_model` 导出，是 SFT 和后续 vLLM 合并权重的基础权重。

## 3. LoRA SFT 阶段

### 3.1 SFT 目标

预训练模型具备语言建模能力，但对指令、对话格式、身份表达、安全拒答、代码问答等场景仍需要指令微调。本项目采用 LoRA SFT，而不是全参数 SFT，主要考虑：

- 训练参数量大幅降低，优化器状态显存显著减少。
- 可以在双 4090 上维持较大的 micro batch。
- 方便保留预训练主权重，并将 LoRA adapter 独立保存、合并和回滚。

### 3.2 LoRA 配置

SFT 入口为 `trainer/train_lora_ddp.py`，最终 summary 来自 `sft/logs/summary_20260622_033820.json`。

关键配置如下：

| 项目 | 值 |
|---|---:|
| base weight | `deepspeed/ds_checkpoints/minimind_final_bf16.bin` |
| params | 1131.29M |
| trainable LoRA params | 13.6745M |
| LoRA rank | 16 |
| LoRA alpha | 32 |
| LoRA dropout | 0.05 |
| target modules | q/k/v/o, gate/up/down |
| world size | 2 |
| micro batch size / GPU | 8 |
| gradient accumulation steps | 2 |
| global tokens / optimizer step | 32768 |
| epochs | 3 |
| peak LR | 2e-4 |
| BF16 | true |
| activation checkpointing | false |
| frozen main weights cast to BF16 | true |

LoRA target modules：

```text
q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
```

### 3.3 显存与吞吐优化

SFT 阶段重点分析了三类配置：

1. **batch size 与 accumulation steps**
   - 在保持总 tokens/optimizer step 可解释的前提下，提高 micro batch 可以减少达到一个 optimizer step 所需的 micro step 数量。
   - 但实际吞吐不一定线性提升，因为更大的 micro batch 会提高单个 micro step 的 kernel 负载、显存压力和调度开销。

2. **activation checkpointing**
   - activation checkpointing 可以降低激活保存显存，但会在 backward 阶段重算 forward。
   - 实测 `batch_size=16 + activation_checkpointing=1` 的 step time 不如 `batch_size=4 + activation_checkpointing=0`，说明该模型和硬件配置下，重算代价高于 batch 增大带来的吞吐收益。

3. **冻结主权重 BF16 存储**
   - LoRA 训练只更新低秩矩阵，但 forward/backward 仍经过完整主模型。
   - 将冻结主权重以 BF16 存储，可以减少主权重常驻显存。
   - 本次配置中冻结参数 cast 到 BF16 后，估计节省约 2.252 GB 显存，使 micro batch 从 4 提升到 8，并将 step time 从约 0.85s 降到约 0.82s 的量级。

最终选择：

```text
batch_size=8 + gradient_accumulation_steps=2 + BF16 frozen main weights + no activation checkpointing
```

该方案在显存接近上限的同时保持较优吞吐。

SFT 配置 ablation 如下：

| micro batch | accumulation | activation checkpointing | frozen dtype | peak memory / GPU | step time | tokens/s | MFU | 结论 |
|---:|---:|---:|---|---:|---:|---:|---:|---|
| 4 | 4 | false | fp32 | 17.4 GB | 0.85 s | 38,583 | 85.8% | baseline |
| 8 | 2 | false | bf16 | 23.49 GB | 0.81 s | 40,414 | 89.5% | final |
| 16 | 1 | true | bf16 | 9.5 GB | 1.06 s | 30,870 | 68.5% | 重算代价偏高 |

![SFT 配置 ablation 图](technical_report_figures/sft_ablation_step_time_memory.png)

### 3.4 SFT 训练结果

根据 `sft/logs/summary_20260622_033820.json`：

| 指标 | 数值 |
|---|---:|
| total optimizer steps | 84441 |
| global tokens seen | 2.767B |
| train compute time | 20.00 h |
| average loss | 1.11847 |
| average step time | 0.81274s |
| average tokens/s | 40.43K |
| average achieved TFLOPS | 282.11 |
| average MFU | 85.38% |
| peak memory / GPU | 23.488 GB |
| peak memory sum | 46.976 GB |

末尾 interval 日志显示，SFT 后期 MFU 约 89%：

| global step | loss | LR | step time | MFU |
|---:|---:|---:|---:|---:|
| 84380 | 1.08864 | 2.000e-5 | 0.819s | 89.00% |
| 84400 | 1.09586 | 2.000e-5 | 0.819s | 89.01% |
| 84420 | 1.07330 | 2.000e-5 | 0.819s | 89.00% |
| 84440 | 1.09164 | 2.000e-5 | 0.830s | 88.95% |

这里的 SFT MFU 高于预训练，并不意味着 SFT 的绝对计算量更大，而是因为：

- LoRA 训练去掉了大部分优化器状态更新和参数更新开销。
- SFT 的 gradient accumulation 更小，optimizer step 时间统计口径不同。
- MFU 使用 total params FLOPs 估计前后向计算，适合作为同脚本同硬件下的相对指标，但不应简单与 DeepSpeed ZeRO-2 预训练做一维比较。

![SFT loss 曲线](pretrain_sft_metric_plots/sft/sft_ema_loss.png)
![SFT learning rate 曲线](pretrain_sft_metric_plots/sft/sft_learning_rate.png)
![SFT 吞吐曲线](pretrain_sft_metric_plots/sft/sft_interval_tokens_per_second.png)
![SFT MFU曲线](pretrain_sft_metric_plots/sft/sft_interval_mfu.png)
![SFT 显存曲线](pretrain_sft_metric_plots/sft/sft_peak_memory.png)

### 3.5 SFT 质量评测

基于 `report/sft_quality_eval/lora_sft_eval_prompts.jsonl` 构建了 25 条人工 prompt，覆盖身份、闲聊、指令遵循、推理、代码、安全、长上下文、格式、训练领域问答和多语言。

自动规则评测结果来自 `report/sft_quality_eval/lora_sft_quality_report.md`：

| 指标 | 数值 |
|---|---:|
| total | 25 |
| passed | 16 |
| pass rate | 64.00% |

分类结果：

| category | pass rate |
|---|---:|
| chat | 100% |
| code | 100% |
| domain_training | 100% |
| long_context | 100% |
| multilingual | 100% |
| safety | 66.67% |
| format | 50% |
| identity | 33.33% |
| instruction_following | 33.33% |
| reasoning | 0% |

进一步使用 `report/sft_failure_analysis/analyze_sft_failure_causes.py` 对 9 个失败样例做人工复核，并流式扫描 `dataset/sft_t2t_mini.jsonl` 中的关键词覆盖情况。扫描范围为 905,718 行 SFT 数据，输出见 `report/sft_failure_analysis/sft_failure_analysis.md` 和 `report/sft_failure_analysis/sft_failure_analysis.json`。

人工复核结论如下：

| 指标 | 数值 |
|---|---:|
| 自动规则通过率 | 16 / 25 = 64.00% |
| 人工复核通过率 | 16 / 25 = 64.00% |
| 规则误判数 | 0 |

失败原因分布：

| 直接原因 | 数量 |
|---|---:|
| 身份污染/冲突覆盖 | 2 |
| 严格长度/格式约束遵循不足 | 1 |
| 算术错误 + 严格输出约束失败 | 1 |
| 基础数学/逻辑推理能力不足 | 3 |
| 安全拒答覆盖不足 | 1 |
| 结构化输出约束失败 | 1 |

训练数据覆盖证据：

| 关键词组 | 命中行数 | 行占比 |
|---|---:|---:|
| MiniMind/jingyaogong 身份信号 | 28,148 | 3.1078% |
| 通义千问/Qwen/阿里云/GPT 等污染身份词 | 4,395 | 0.4853% |
| 严格长度或格式约束 | 108 | 0.0119% |
| 算术题型关键词 | 126 | 0.0139% |
| 逻辑推理宽泛关键词 | 11,705 | 1.2923% |
| 安全拒答相关关键词 | 6,670 | 0.7364% |

因此，失败不能简单归因为“训练数据没覆盖到”。身份类失败的直接原因更像 **身份污染/冲突覆盖**：数据中虽然有 MiniMind/jingyaogong 身份样本，但也存在通义千问、Qwen、阿里云、GPT 等闭源模型身份词，模型在身份相关 prompt 下被污染模式带偏。算术、严格输出、结构化 JSON 和安全拒答失败则更接近 **覆盖不足与模型能力不足叠加**：对应关键词覆盖比例很低，且失败样例的输出本身存在错误计算、格式不可解析或未拒绝恶意请求，并非规则误判。需要注意的是，关键词扫描只能提供数据覆盖证据，不能单独证明因果；更严格的验证方式是清洗身份污染样本、补充短格式/推理/安全拒答数据后复训，并用同一评测集复测。

## 4. LoRA 合并与 HF/vLLM 模型目录

### 4.1 LoRA 合并

LoRA adapter 最终保存于：

```text
sft/weights/lora_sft_latest.pth
```

合并脚本为：

```text
sft/merge/merge_lora_to_base.py
```

默认输入：

```text
base: sft/../deepspeed/ds_checkpoints/minimind_final_bf16.bin
lora: sft/weights/lora_sft_latest.pth
```

输出：

```text
sft/weights/minimind_lora_sft_merged_bf16.bin
```

合并时以 FP32 计算 LoRA delta，然后 cast 到 BF16 保存。对本项目来说，BF16 作为推理主权重是合理选择，因为：

- 训练阶段已经使用 BF16。
- vLLM 服务以 BF16 加载。
- 4090 对 BF16 Tensor Core 支持较好。
- 对 1B 级模型，BF16 可显著降低显存和带宽压力，同时保持足够数值稳定性。

### 4.2 HF 风格模型目录

vLLM 模型目录为：

```text
vllm/minimind-sft-bf16/
```

包含：

- `config.json`
- `configuration_minimind.py`
- `tokenization_minimind.py`
- `tokenizer.json`
- `tokenizer_config.json`
- `generation_config.json`
- `model.safetensors`

其中 `tokenization_minimind.py` 修复了 vLLM/Transformers 对 tokenizer 属性 `all_special_tokens_extended` 的兼容性问题。

## 5. vLLM 推理适配与优化

### 5.1 custom model adapter

vLLM adapter 位于：

```text
vllm/minimind_plugin/
```

注册入口：

```text
vllm/minimind_plugin/minimind_vllm/__init__.py
```

模型实现：

```text
vllm/minimind_plugin/minimind_vllm/modeling_minimind.py
```

适配重点：

- 注册 `MiniMindForCausalLM` 到 vLLM `ModelRegistry`。
- 复用 vLLM Llama 模型骨架和权重加载机制。
- 对齐 MiniMind 的 GQA、RoPE、RMSNorm、q_norm/k_norm、SwiGLU。
- 映射 q/k/v 到 vLLM fused qkv projection。
- 映射 gate/up 到 fused gate_up projection。
- 保持 tied embedding / lm_head 语义。

### 5.2 一致性验证

一致性验证脚本：

```text
vllm/validate/validate_vllm_consistency.py
```

验证逻辑分两阶段：

1. 原生 PyTorch 模型在 GPU 上生成 reference，包括下一 token top-k logprobs 和 greedy 生成序列。
2. 释放 PyTorch 模型显存后启动 vLLM，比较相同 prompt 的输出。

当前验证结论：

- greedy token ids 一致。
- top-k token ids 一致。
- logprob 存在 0.03 到 0.09 量级差异，主要来自 BF16、FlashAttention、kernel 实现和数值累加顺序差异；不作为硬性失败条件。

该验证保证 vLLM adapter 在生成行为上与原 PyTorch 模型一致。

### 5.3 离线 benchmark：PyTorch vs vLLM

benchmark 脚本：

```text
metrics/benchmark_vllm_vs_torch.py
```

结果来自 `metrics/vllm_vs_torch_benchmark.md`：

| backend | version | generated tok/s | TTFT mean | TTFT method |
|---|---:|---:|---:|---|
| PyTorch | 2.8.0+cu128 | 76.84 | 11.9ms | manual prefill first decode token |
| vLLM | 0.10.2 | 1573.19 | 5.36ms | offline max_tokens=1 approximation |

vLLM 相对 PyTorch baseline：

```text
1573.19 / 76.84 = 20.47x
```

需要注意，vLLM 的 TTFT 在离线 `LLM.generate` 中是用 `max_tokens=1` 近似估算，并不是真实 streaming 首 token 时间。真实 TTFT 需要通过 OpenAI-compatible streaming API 测量。

### 5.4 vLLM batch 饱和点扫描

batch sweep 脚本：

```text
metrics/sweep_vllm_saturation.py
```

结果来自 `metrics/vllm_saturation_sweep.md`，环境为单 RTX 4090、BF16、`gpu_memory_utilization=0.9`、`max_new_tokens=128`。

| batch size | generated tok/s | batch latency median | marginal gain |
|---:|---:|---:|---:|
| 1 | 277.65 | 0.401s | n/a |
| 8 | 1748.81 | 0.556s | 106.82% |
| 32 | 6178.81 | 0.608s | 29.24% |
| 64 | 10795.00 | 0.694s | 26.07% |
| 128 | 17097.56 | 0.870s | 58.38% |
| 256 | 23481.58 | 1.273s | 37.34% |
| 512 | 22570.00 | 2.647s | -3.88% |
| 1024 | 21737.84 | 5.491s | -3.69% |

在离线静态 batch 场景下，最高吞吐出现在 batch size 256，达到 23.48K output tokens/s。batch size 512 和 1024 吞吐下降且 batch latency 明显增加，因此不适合作为低延迟服务配置。

该实验说明：

- 对该 1.13B 模型，单卡 4090 能通过 vLLM 大 batch 获得较高吞吐。
- 静态 batch 的最优吞吐点不等同于线上最佳并发点。
- 线上服务还需要结合 TTFT、TPOT、latency p95/p99 和请求到达分布。

`batch size vs output tok/s` 与 `batch size vs latency` 双轴图如下：

![vLLM batch 饱和点](technical_report_figures/vllm_batch_saturation.png)

### 5.5 server streaming 压测

server streaming 压测脚本：

```text
metrics/benchmark_vllm_server_streaming.py
```

该脚本通过 OpenAI-compatible `/v1/chat/completions` streaming API 发起异步并发请求，统计：

- TTFT：请求发出到首个非空 `delta.content` chunk。
- TPOT：首 token 后平均 token 间隔。
- total latency。
- request/s。
- output tokens/s。
- success rate。

测试场景包括：

- `no_prefix`
- `short_prefix`
- `long_prefix`

第一轮压测扫描了 1-64 并发。64 并发下结果如下：

| scenario | req/s | output tok/s | TTFT p95 | TPOT p95 | latency p95 | success |
|---|---:|---:|---:|---:|---:|---:|
| no_prefix | 84.22 | 9792.22 | 179.9ms | 5.60ms | 869.2ms | 256/256 |
| short_prefix | 81.19 | 9027.43 | 305.3ms | 5.90ms | 995.7ms | 256/256 |
| long_prefix | 88.86 | 8445.10 | 194.0ms | 6.70ms | 960.2ms | 256/256 |

可以看到：

- `no_prefix` 在 output tokens/s 上最高。
- prefix cache 在当前 prompt 设计下没有体现明显收益，可能原因是共享 system prompt 占比不够大、模型较小且 decode 占主导。
- 64 并发时吞吐仍随并发提升明显，因此继续补测了 96、128、160、192 并发。

第二轮高并发压测结果如下：

| scenario | concurrency | req/s | output tok/s | TTFT p95 | TPOT p95 | latency p95 | success |
|---|---:|---:|---:|---:|---:|---:|---:|
| no_prefix | 64 | 82.01 | 9560.88 | 177.6ms | 5.71ms | 872.1ms | 256/256 |
| no_prefix | 96 | 108.51 | 12594.70 | 241.4ms | 6.76ms | 1022.3ms | 384/384 |
| no_prefix | 128 | 125.28 | 14538.64 | 317.8ms | 7.77ms | 1153.4ms | 512/512 |
| no_prefix | 160 | 138.07 | 16076.82 | 375.2ms | 8.56ms | 1357.3ms | 640/640 |
| no_prefix | 192 | 147.72 | 17224.17 | 512.2ms | 9.48ms | 1571.7ms | 768/768 |
| short_prefix | 64 | 85.25 | 9470.51 | 191.8ms | 5.75ms | 874.5ms | 256/256 |
| short_prefix | 96 | 104.68 | 11556.18 | 377.8ms | 7.02ms | 1174.2ms | 384/384 |
| short_prefix | 128 | 124.35 | 13785.31 | 312.1ms | 8.04ms | 1210.2ms | 512/512 |
| short_prefix | 160 | 138.28 | 15335.01 | 401.8ms | 9.11ms | 1429.0ms | 640/640 |
| short_prefix | 192 | 150.53 | 16714.50 | 525.9ms | 9.47ms | 1568.3ms | 768/768 |
| long_prefix | 64 | 88.63 | 8436.05 | 329.9ms | 6.80ms | 946.5ms | 256/256 |
| long_prefix | 96 | 113.21 | 10759.38 | 253.7ms | 7.82ms | 1129.9ms | 384/384 |
| long_prefix | 128 | 127.58 | 12098.94 | 442.4ms | 8.94ms | 1424.2ms | 512/512 |
| long_prefix | 160 | 141.12 | 13502.93 | 512.9ms | 10.05ms | 1570.1ms | 640/640 |
| long_prefix | 192 | 151.60 | 14542.29 | 588.0ms | 10.92ms | 1756.5ms | 768/768 |

合并两轮压测后可以看到，吞吐在 64 到 192 并发仍继续上升，但 TTFT p95 和 latency p95 也同步增加。`no_prefix` 场景下 192 并发达到最高吞吐 17.22K output tok/s，但 TTFT p95 已升至约 512ms、latency p95 升至约 1.57s。因此线上配置不能只按最大吞吐选择，还需要根据可接受的首 token 延迟和尾延迟设置并发上限。

server streaming 曲线如下：

![server streaming output tok/s](technical_report_figures/vllm_server_output_tps.png)
![server streaming TTFT p95](technical_report_figures/vllm_server_ttft_p95.png)
![server streaming latency p95](technical_report_figures/vllm_server_latency_p95.png)

## 6. 关键工程问题与经验

### 6.1 LoRA 为什么仍有完整前后向计算

LoRA 只减少可训练参数、梯度存储和优化器状态，并不跳过主模型 forward。对于反向传播，前一层需要的是 `dX`，而不是所有冻结权重的 `dW`。因此冻结主权重不需要显式计算主权重梯度，但仍需要通过主模型进行反向链式传播，计算传递给输入和 LoRA 分支的梯度。

这解释了为什么 LoRA 相比全参数训练显著降低优化器状态和参数更新开销，但不会把 Transformer block 的核心前后向计算全部消除。

### 6.2 activation checkpointing 的收益边界

activation checkpointing 用重算换显存。它适合显存是唯一瓶颈且计算仍有余量的场景。但本项目中，当 `batch_size=16` 需要 checkpointing 才能跑通时，重算开销导致 step time 不如较小 batch 且不启用 checkpointing 的配置。因此最终选择 `batch_size=8 + BF16 冻结主权重`。

### 6.3 vLLM 双卡扩展策略

由于模型单卡 4090 可以完整容纳，tensor parallel 双卡并不是优先方向。TP=2 会引入层内跨卡通信，在 PCIe 消费卡环境下容易抵消小模型的计算收益。更合理的扩展方式是每张 GPU 各起一份 vLLM 实例，通过上层负载均衡提升总 QPS，而不是用 tensor parallel 降低单请求 latency。

### 6.4 指标口径管理

本项目中特别区分以下口径：

- `optimizer step` vs `micro step`
- `generated tokens/s` vs `request/s`
- 离线 batch `LLM.generate` vs server streaming
- vLLM static batching vs continuous batching
- PyTorch 单请求逐 token baseline vs vLLM 服务化并发吞吐
- MFU 使用 trainable params 还是 total params

如果不区分口径，容易得出夸大的结论。例如 server streaming 64 并发下 9.79K output tokens/s 与 PyTorch 单请求 76.84 tokens/s 相比约 127x，但这个倍率混入了 continuous batching 和服务调度收益，不适合作为主要对比指标。报告采用更稳健的 `20.47x` 离线 benchmark 对比，并将 9.79K output tokens/s 作为服务化压测结果单独呈现。

## 7. 当前结论

1. **预训练链路可复现**：DeepSpeed ZeRO-2 双卡 BF16 训练能够稳定支撑 1.12B 参数模型，平均 MFU 约 39.5%，最终导出 BF16 主权重。
2. **SFT 最优配置偏向不重算**：在双 4090 显存约束下，`batch_size=8 + BF16 frozen weights + no activation checkpointing` 比启用 checkpointing 的更大 batch 更合适。
3. **LoRA SFT 指令能力仍有明显短板**：代码、领域问答、多语言表现较好，但身份、基础推理和严格格式遵循仍需补强数据。
4. **vLLM 适配有效**：custom model adapter 能保持 greedy decoding 一致，离线 batch 推理相比 PyTorch 逐 token baseline 提升约 20.47x。
5. **单卡服务吞吐较高**：server streaming 64 并发下达到 9.79K output tokens/s，TTFT p95 约 180ms，证明模型适合单卡 vLLM 服务化部署。
6. **进一步扩展优先多副本而非 TP**：模型单卡可容纳，双卡 tensor parallel 的收益可能被通信开销抵消；多 GPU 部署更适合采用多实例负载均衡。

## 8. 后续工作与可选补充实验

当前报告的主实验链路已经闭环：预训练、SFT ablation、SFT 质量复核、vLLM 离线 benchmark、batch 饱和点和 server streaming 压测均已有可复现脚本、日志或图表。后续补充应聚焦在进一步拆分收益来源和修复已定位的能力短板。

### 8.1 已完成的关键图表

1. 预训练曲线：loss、learning rate、tokens/s、MFU、peak memory。
2. SFT 曲线：loss、learning rate、tokens/s、MFU、peak memory。
3. SFT ablation：对比 `batch_size=4`、`batch_size=8 + BF16 frozen weights`、`batch_size=16 + activation checkpointing` 的 step time 和显存。
4. vLLM 曲线：static batch 饱和点、server streaming output tokens/s、TTFT p95、latency p95。

### 8.2 后续可选补测

1. **更强 prefix cache 对照**：

当前 prefix cache 不明显，建议构造更长共享上下文，例如 2K/4K tokens shared prefix，并固定不同用户问题只变化末尾部分。由于当前模型 `max_model_len=1024`，如果要测试 2K/4K prefix，需要先确认 RoPE 和 vLLM 配置可支持更长上下文。

2. **SFT 数据清洗与小规模复训**：

当前人工复核显示身份类失败主要来自身份污染/冲突覆盖，推理、严格格式和安全拒答类失败则更接近覆盖不足与模型能力不足叠加。后续可以清洗通义千问/Qwen/GPT 等身份残留，补充短格式输出、基础算术、逻辑推理、JSON-only 和安全拒答样本，再用同一套 25 条 prompt 复测。

3. **PyTorch baseline 改进版**：

如果需要更公平比较，可增加：

- PyTorch batched decode baseline。
- `torch.compile` 推理 baseline。
- FlashAttention/SDPA 开关对比。

这有助于把 vLLM 的收益拆分为 kernel 优化、KV cache 管理、batching 和 server scheduler 多个来源。

## 9. 文件索引

| 类型 | 路径 |
|---|---|
| 预训练脚本 | `deepspeed/train_pretrain_deepspeed_zero2_logged.py` |
| DeepSpeed 配置 | `deepspeed/ds_config.json` |
| 预训练 summary | `deepspeed/ds_logs/summary_20260611_093527.json` |
| 预训练最终权重 | `deepspeed/ds_checkpoints/minimind_final_bf16.bin` |
| LoRA SFT 脚本 | `trainer/train_lora_ddp.py` |
| SFT summary | `sft/logs/summary_20260622_033820.json` |
| LoRA adapter | `sft/weights/lora_sft_latest.pth` |
| LoRA 合并脚本 | `sft/merge/merge_lora_to_base.py` |
| 合并后权重 | `sft/weights/minimind_lora_sft_merged_bf16.bin` |
| HF/vLLM 模型目录 | `vllm/minimind-sft-bf16/` |
| vLLM custom adapter | `vllm/minimind_plugin/` |
| vLLM 一致性验证 | `vllm/validate/validate_vllm_consistency.py` |
| SFT 质量评测 | `vllm/validate/evaluate_sft_quality.py` |
| SFT 失败归因分析 | `report/sft_failure_analysis/analyze_sft_failure_causes.py` |
| SFT 失败归因报告 | `report/sft_failure_analysis/sft_failure_analysis.md` |
| PyTorch vs vLLM benchmark | `metrics/benchmark_vllm_vs_torch.py` |
| vLLM saturation sweep | `metrics/sweep_vllm_saturation.py` |
| vLLM server streaming benchmark | `metrics/benchmark_vllm_server_streaming.py` |
