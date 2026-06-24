# MiniMind 1B Training, LoRA SFT and vLLM Serving

本仓库是一个 MiniMind/Llama-like Causal LM 的端到端工程实验，覆盖模型扩参、DeepSpeed ZeRO-2 预训练、LoRA SFT 微调、LoRA 合并、HF/safetensors 导出、自定义 vLLM 适配和推理压测。

项目基于原始 MiniMind 仓库扩展而来，原仓库地址为：https://github.com/jingyaogong/minimind 。本仓库在其模型和训练代码基础上补充了 1B 级扩参、DeepSpeed ZeRO-2 日志化训练、LoRA SFT 调优、vLLM custom model adapter、压测脚本和技术报告。

核心目标不是训练一个生产级大模型，而是完整走通 1B 级模型训练与服务化链路，并用日志、曲线和 benchmark 解释训练效率、显存瓶颈和推理吞吐收益。

## 项目要点

- 将 MiniMind 风格模型扩展到约 1.13B 参数，使用双 RTX 4090 + DeepSpeed ZeRO-2 做 BF16 预训练。
- 预训练脚本记录 step、interval、summary 三类日志，并统计 tokens/s、step time、peak memory、achieved TFLOPS 和 MFU。
- 基于 LoRA 做 SFT，比较 batch size、gradient accumulation、activation checkpointing、冻结主权重 BF16 存储等配置。
- 完成 LoRA 权重合并和 HF 风格模型目录导出。
- 编写 vLLM custom model adapter，适配自定义 MiniMind 结构。
- 提供 PyTorch/vLLM 一致性验证、离线吞吐 benchmark、batch 饱和点扫描和 OpenAI-compatible server streaming 压测脚本。
- `report/technical_report.md` 汇总了预训练、SFT、vLLM 适配和压测结果。

## 目录结构

```text
.
├── dataset/                    # 数据集加载代码；大规模 jsonl 数据不纳入 Git
├── deepspeed/                  # DeepSpeed ZeRO-2 预训练脚本和配置
├── metrics/                    # vLLM/PyTorch benchmark 与压测脚本
├── model/                      # MiniMind 模型、LoRA 工具和 tokenizer 配置
├── report/                     # 技术报告、图表和小型评测结果
├── sft/                        # LoRA 合并脚本；训练权重不纳入 Git
├── trainer/                    # 普通预训练、LoRA SFT、tokenizer 训练脚本
└── vllm/                       # HF 风格模型目录、vLLM plugin、验证脚本
```

## 环境说明

本项目主要在 Linux + Python 3.12 + CUDA GPU 环境下验证。预训练和 SFT 使用 PyTorch/DeepSpeed，推理服务使用 vLLM。

建议分别准备训练环境和 vLLM 环境，避免 PyTorch/CUDA/vLLM 版本约束互相影响：

```bash
# training env
python -m venv .venv
source .venv/bin/activate
python -m pip install torch transformers deepspeed tqdm

# vLLM env
uv venv .venv-vllm --python 3.12
source .venv-vllm/bin/activate
uv pip install vllm transformers safetensors
uv pip install --no-build-isolation -e vllm/minimind_plugin
```

如果是双 RTX 4090 这类无 NVLink 环境，训练和服务启动时建议显式禁用 P2P：

```bash
export NCCL_P2P_DISABLE=1
```

## 数据与权重

大规模数据集、checkpoint、LoRA 权重、合并权重、safetensors 模型文件不适合直接上传 GitHub，已通过 `.gitignore` 排除。

本地运行时需要自行准备或从外部 artifact 下载以下文件：

| 用途 | 默认路径 |
|---|---|
| 预训练数据 | `dataset/pretrain_t2t.jsonl` |
| SFT 数据 | `dataset/sft_t2t_mini.jsonl` |
| DeepSpeed checkpoint | `deepspeed/ds_checkpoints/` |
| 最终 BF16 主权重 | `deepspeed/ds_checkpoints/minimind_final_bf16.bin` |
| LoRA adapter | `sft/weights/lora_sft_latest.pth` |
| 合并后权重 | `sft/weights/minimind_lora_sft_merged_bf16.bin` |
| vLLM safetensors 权重 | `vllm/minimind-sft-bf16/model.safetensors` |

仓库保留 `vllm/minimind-sft-bf16/config.json`、`configuration_minimind.py`、`tokenization_minimind.py`、`tokenizer.json` 等小型配置文件，便于复现目录结构。

## 预训练

DeepSpeed 配置位于 `deepspeed/ds_config.json`，主入口为 `deepspeed/train_pretrain_deepspeed_zero2_logged.py`。

示例：

```bash
cd deepspeed
NCCL_P2P_DISABLE=1 deepspeed --num_gpus 2 train_pretrain_deepspeed_zero2_logged.py \
  --deepspeed --deepspeed_config ds_config.json \
  --data_path ../dataset/pretrain_t2t.jsonl \
  --log_dir ./ds_logs \
  --save_dir ./ds_checkpoints
```

日志产物默认包括：

- `deepspeed/ds_logs/steps_*.jsonl`
- `deepspeed/ds_logs/metrics_*.jsonl`
- `deepspeed/ds_logs/summary_*.json`

这些原始日志默认不纳入 Git。报告中的曲线图和关键结果已整理在 `report/`。

## LoRA SFT

SFT 主入口为 `trainer/train_lora_ddp.py`。当前报告中的较优配置是 `batch_size=8`、`accumulation_steps=2`、不开启 activation checkpointing、冻结主权重按 BF16 存储。

示例：

```bash
cd trainer
NCCL_P2P_DISABLE=1 torchrun --nproc_per_node=2 train_lora_ddp.py \
  --data_path ../dataset/sft_t2t_mini.jsonl \
  --base_weight_path ../deepspeed/ds_checkpoints/minimind_final_bf16.bin \
  --batch_size 8 \
  --accumulation_steps 2 \
  --cast_frozen_to_dtype 1 \
  --activation_checkpointing 0 \
  --output_dir ../sft/weights \
  --log_dir ../sft/logs
```

LoRA 合并：

```bash
cd sft/merge
python merge_lora_to_base.py \
  --base_weight_path ../../deepspeed/ds_checkpoints/minimind_final_bf16.bin \
  --lora_weight_path ../weights/lora_sft_latest.pth \
  --output_path ../weights/minimind_lora_sft_merged_bf16.bin \
  --output_dtype bfloat16
```

## vLLM 适配与验证

安装本地 plugin：

```bash
uv pip install --no-build-isolation -e vllm/minimind_plugin
```

一致性验证：

```bash
cd vllm/validate
python validate_vllm_consistency.py \
  --model_dir ../minimind-sft-bf16 \
  --torch_weight_path ../../sft/weights/minimind_lora_sft_merged_bf16.bin \
  --max_new_tokens 64 \
  --top_k 10
```

OpenAI-compatible server：

```bash
NCCL_P2P_DISABLE=1 vllm serve ./vllm/minimind-sft-bf16 \
  --trust-remote-code \
  --dtype bfloat16 \
  --max-model-len 1024 \
  --gpu-memory-utilization 0.85 \
  --served-model-name minimind-sft-bf16 \
  --port 8000
```

服务压测：

```bash
python metrics/benchmark_vllm_server_streaming.py \
  --base_url http://127.0.0.1:8000 \
  --model minimind-sft-bf16 \
  --concurrency_values 1,2,4,8,16,32,64 \
  --requests_per_worker 4 \
  --max_tokens 128
```

## 报告与结果

主要报告：

- `report/technical_report.md`
- `report/项目前期研究.md`
- `report/MiniMind 性能分析报告.pdf`

报告相关二级目录：

- `report/research_figs/`：前期研究图片
- `report/pretrain_sft_metric_plots/`：预训练/SFT 曲线脚本和图片
- `report/technical_report_figures/`：技术报告结构图、ablation、vLLM 曲线
- `report/sft_quality_eval/`：SFT 质量评测 prompt 和结果
- `report/sft_failure_analysis/`：SFT 失败归因脚本和结果
- `report/oom_analysis/`：OOM 分析记录

## 大文件说明

为了避免仓库体积过大，以下文件没有随 GitHub 仓库上传。如果需要完整复现实验，需要自行准备这些数据或从外部 artifact 下载到对应路径：

- 数据集：`dataset/*.jsonl`
- DeepSpeed checkpoint：`deepspeed/ds_checkpoints/`
- 原始训练日志：`deepspeed/ds_logs/`、`sft/logs/`、`sft/bin/`
- SFT 权重：`sft/weights/`
- vLLM 导出大权重：`vllm/minimind-sft-bf16/model.safetensors`
- HuggingFace cache：`.hf-cache/`
- Python cache、虚拟环境、编辑器缓存和系统临时文件

其中数据集可参考原 MiniMind 仓库获取：https://github.com/jingyaogong/minimind 。

仓库中保留的是代码、配置、技术报告、图表和小型 benchmark 结果。模型权重和训练数据体积较大，更适合放在 HuggingFace Hub、Release artifact、网盘或对象存储中单独分发。
