# vLLM Server Streaming Benchmark

- generated_at: `2026-06-24 08:42:12`
- base_url: `http://127.0.0.1:8000`
- model: `minimind-sft-bf16`
- tokenizer_dir: `vllm/minimind-sft-bf16`
- max_tokens: `128`
- num_prompts: `25`

说明：TTFT 来自 streaming 响应中首个非空 `delta.content` chunk；TPOT 使用 `(total_latency - TTFT) / (output_tokens - 1)` 估算。`short_prefix` 和 `long_prefix` 通过共享 system prompt 观察 prefix cache，`concurrency` sweep 用固定并发 worker 持续补请求，以更接近 continuous batching。

| scenario | concurrency | req/s | output tok/s | TTFT p50 | TTFT p95 | TPOT p50 | TPOT p95 | latency p50 | latency p95 | success |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| no_prefix | 64 | 82.01 | 9560.88 | 0.0817s | 0.1776s | 0.0054s | 0.0057s | 0.7450s | 0.8721s | 256/256 |
| no_prefix | 96 | 108.51 | 12594.70 | 0.1051s | 0.2414s | 0.0061s | 0.0068s | 0.8753s | 1.0223s | 384/384 |
| no_prefix | 128 | 125.28 | 14538.64 | 0.1403s | 0.3178s | 0.0069s | 0.0078s | 0.9995s | 1.1534s | 512/512 |
| no_prefix | 160 | 138.07 | 16076.82 | 0.1719s | 0.3752s | 0.0076s | 0.0086s | 1.1147s | 1.3573s | 640/640 |
| no_prefix | 192 | 147.72 | 17224.17 | 0.2035s | 0.5122s | 0.0085s | 0.0095s | 1.2460s | 1.5717s | 768/768 |
| short_prefix | 64 | 85.25 | 9470.51 | 0.0500s | 0.1918s | 0.0054s | 0.0057s | 0.7289s | 0.8745s | 256/256 |
| short_prefix | 96 | 104.68 | 11556.18 | 0.0935s | 0.3778s | 0.0063s | 0.0070s | 0.8737s | 1.1742s | 384/384 |
| short_prefix | 128 | 124.35 | 13785.31 | 0.1329s | 0.3121s | 0.0071s | 0.0080s | 1.0022s | 1.2102s | 512/512 |
| short_prefix | 160 | 138.28 | 15335.01 | 0.1737s | 0.4018s | 0.0079s | 0.0091s | 1.1347s | 1.4290s | 640/640 |
| short_prefix | 192 | 150.53 | 16714.50 | 0.2275s | 0.5259s | 0.0084s | 0.0095s | 1.2986s | 1.5683s | 768/768 |
| long_prefix | 64 | 88.63 | 8436.05 | 0.0475s | 0.3299s | 0.0061s | 0.0068s | 0.7855s | 0.9465s | 256/256 |
| long_prefix | 96 | 113.21 | 10759.38 | 0.0879s | 0.2537s | 0.0070s | 0.0078s | 0.9191s | 1.1299s | 384/384 |
| long_prefix | 128 | 127.58 | 12098.94 | 0.1281s | 0.4424s | 0.0079s | 0.0089s | 1.0444s | 1.4242s | 512/512 |
| long_prefix | 160 | 141.12 | 13502.93 | 0.1856s | 0.5129s | 0.0087s | 0.0101s | 1.2046s | 1.5701s | 640/640 |
| long_prefix | 192 | 151.60 | 14542.29 | 0.2326s | 0.5880s | 0.0093s | 0.0109s | 1.2955s | 1.7565s | 768/768 |

## Best Throughput

- `long_prefix`: concurrency `192`, output tok/s `14542.29`, TTFT p95 `0.5880s`
- `no_prefix`: concurrency `192`, output tok/s `17224.17`, TTFT p95 `0.5122s`
- `short_prefix`: concurrency `192`, output tok/s `16714.50`, TTFT p95 `0.5259s`
