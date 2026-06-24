# vLLM vs PyTorch Benchmark

- generated_at: `2026-06-23 13:41:09`
- model_dir: `vllm/minimind-sft-bf16`
- torch_weight_path: `sft/weights/minimind_lora_sft_merged_bf16.bin`
- device: `cuda`
- dtype: `bfloat16`
- max_new_tokens: `128`
- prompts: `8`
- repeat: `3`
- vllm_batch_size: `256`

## Summary

| backend | version | generated tok/s | TTFT mean | TTFT median | TTFT method |
|---|---:|---:|---:|---:|---|
| PyTorch | `2.8.0+cu128` | 76.84 | 0.0119s | 0.0119s | manual_prefill_first_decode_token |
| vLLM | `0.10.2` | 1573.19 | 0.0054s | 0.0053s | offline_llm_generate_max_tokens_1_approx |

- vLLM / PyTorch throughput speedup: `20.47x`

说明：vLLM 的离线 `LLM.generate` 接口不暴露真实 streaming 首 token 时间；这里用 `max_tokens=1` 的单请求总耗时作为 TTFT 近似值，包含调度和一次生成开销。真实线上 TTFT 建议用 vLLM OpenAI server 的 streaming 响应首 chunk 单独测。
