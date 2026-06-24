# vLLM Saturation Sweep

- generated_at: `2026-06-23 08:39:59`
- model_dir: `vllm/minimind-sft-bf16`
- vllm_version: `0.10.2`
- torch_version: `2.8.0+cu128`
- gpu_name: `NVIDIA GeForce RTX 4090`
- dtype: `bfloat16`
- max_new_tokens: `128`
- repeat: `3`
- saturation_ratio: `0.95`

说明：`saturation_batch_size` 是第一个达到该配置最高吞吐指定比例的 batch size，默认比例为 95%。继续增大 batch 如果吞吐提升很小，通常只会增加排队和尾延迟。

## Engine Config

- gpu_memory_utilization: `0.9`
- max_num_batched_tokens: `None`
- max_num_seqs: `None`

- best_batch_size: `256`
- best_generated_tok_s: `23481.58`
- saturation_batch_size: `256`
- saturation_generated_tok_s: `23481.58`

| batch_size | generated tok/s | requests/s median | batch latency median | avg req wall median | marginal gain | ttft approx median |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 277.65 | 2.49 | 0.4012s | 0.4012s | n/a | 0.0055s |
| 2 | 421.11 | 3.81 | 0.5252s | 0.2626s | 51.67% | 0.0048s |
| 4 | 845.56 | 7.41 | 0.5401s | 0.1350s | 100.80% | 0.0025s |
| 8 | 1748.81 | 14.38 | 0.5563s | 0.0695s | 106.82% | 0.0015s |
| 16 | 3288.19 | 27.68 | 0.5781s | 0.0361s | 88.02% | 0.0010s |
| 24 | 4780.96 | 40.43 | 0.5936s | 0.0247s | 45.40% | 0.0009s |
| 32 | 6178.81 | 52.62 | 0.6082s | 0.0190s | 29.24% | 0.0009s |
| 48 | 8562.45 | 72.97 | 0.6578s | 0.0137s | 38.58% | 0.0007s |
| 64 | 10795.00 | 92.24 | 0.6938s | 0.0108s | 26.07% | 0.0007s |
| 128 | 17097.56 | 147.14 | 0.8699s | 0.0068s | 58.38% | 0.0005s |
| 256 | 23481.58 | 201.13 | 1.2728s | 0.0050s | 37.34% | 0.0004s |
| 512 | 22570.00 | 193.40 | 2.6473s | 0.0052s | -3.88% | 0.0003s |
| 1024 | 21737.84 | 186.48 | 5.4912s | 0.0054s | -3.69% | 0.0003s |
