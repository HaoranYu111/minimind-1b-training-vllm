# vLLM Server Streaming Benchmark

- generated_at: `2026-06-23 14:35:47`
- base_url: `http://127.0.0.1:8000`
- model: `minimind-sft-bf16`
- tokenizer_dir: `vllm/minimind-sft-bf16`
- max_tokens: `128`
- num_prompts: `25`

说明：TTFT 来自 streaming 响应中首个非空 `delta.content` chunk；TPOT 使用 `(total_latency - TTFT) / (output_tokens - 1)` 估算。`short_prefix` 和 `long_prefix` 通过共享 system prompt 观察 prefix cache，`concurrency` sweep 用固定并发 worker 持续补请求，以更接近 continuous batching。

| scenario | concurrency | req/s | output tok/s | TTFT p50 | TTFT p95 | TPOT p50 | TPOT p95 | latency p50 | latency p95 | success |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| no_prefix | 1 | 2.68 | 261.49 | 0.0128s | 0.0295s | 0.0036s | 0.0039s | 0.4408s | 0.4704s | 4/4 |
| no_prefix | 2 | 4.15 | 443.69 | 0.0144s | 0.0158s | 0.0041s | 0.0042s | 0.5379s | 0.5386s | 8/8 |
| no_prefix | 4 | 7.23 | 847.31 | 0.0186s | 0.0256s | 0.0042s | 0.0043s | 0.5538s | 0.5581s | 16/16 |
| no_prefix | 8 | 13.70 | 1584.11 | 0.0297s | 0.0445s | 0.0043s | 0.0045s | 0.5691s | 0.5927s | 32/32 |
| no_prefix | 16 | 26.40 | 3082.67 | 0.0257s | 0.0785s | 0.0045s | 0.0047s | 0.5901s | 0.6430s | 64/64 |
| no_prefix | 32 | 49.35 | 5722.81 | 0.0305s | 0.1147s | 0.0047s | 0.0049s | 0.6293s | 0.7052s | 128/128 |
| no_prefix | 64 | 84.22 | 9792.22 | 0.0459s | 0.1799s | 0.0054s | 0.0056s | 0.7244s | 0.8692s | 256/256 |
| short_prefix | 1 | 2.63 | 267.69 | 0.0127s | 0.0129s | 0.0036s | 0.0037s | 0.4740s | 0.4748s | 4/4 |
| short_prefix | 2 | 4.96 | 442.91 | 0.0144s | 0.0185s | 0.0042s | 0.0044s | 0.5332s | 0.5467s | 8/8 |
| short_prefix | 4 | 7.37 | 800.73 | 0.0162s | 0.0272s | 0.0042s | 0.0044s | 0.5540s | 0.5642s | 16/16 |
| short_prefix | 8 | 14.00 | 1508.08 | 0.0217s | 0.0363s | 0.0043s | 0.0046s | 0.5688s | 0.5835s | 32/32 |
| short_prefix | 16 | 26.12 | 2875.77 | 0.0364s | 0.0703s | 0.0045s | 0.0048s | 0.5991s | 0.6441s | 64/64 |
| short_prefix | 32 | 49.27 | 5459.25 | 0.0351s | 0.1203s | 0.0048s | 0.0050s | 0.6364s | 0.7210s | 128/128 |
| short_prefix | 64 | 81.19 | 9027.43 | 0.0490s | 0.3053s | 0.0055s | 0.0059s | 0.7328s | 0.9957s | 256/256 |
| long_prefix | 1 | 4.29 | 248.79 | 0.0167s | 0.0169s | 0.0038s | 0.0040s | 0.1817s | 0.4422s | 4/4 |
| long_prefix | 2 | 6.53 | 430.75 | 0.0200s | 0.0236s | 0.0043s | 0.0045s | 0.2112s | 0.5567s | 8/8 |
| long_prefix | 4 | 9.59 | 821.38 | 0.0226s | 0.0351s | 0.0043s | 0.0046s | 0.4979s | 0.5742s | 16/16 |
| long_prefix | 8 | 16.03 | 1456.79 | 0.0276s | 0.0455s | 0.0045s | 0.0049s | 0.5751s | 0.6091s | 32/32 |
| long_prefix | 16 | 29.22 | 2726.64 | 0.0265s | 0.0805s | 0.0047s | 0.0051s | 0.6152s | 0.6739s | 64/64 |
| long_prefix | 32 | 53.18 | 5016.56 | 0.0266s | 0.1246s | 0.0052s | 0.0055s | 0.6541s | 0.7641s | 128/128 |
| long_prefix | 64 | 88.86 | 8445.10 | 0.0359s | 0.1940s | 0.0062s | 0.0067s | 0.7858s | 0.9602s | 256/256 |

## Best Throughput

- `long_prefix`: concurrency `64`, output tok/s `8445.10`, TTFT p95 `0.1940s`
- `no_prefix`: concurrency `64`, output tok/s `9792.22`, TTFT p95 `0.1799s`
- `short_prefix`: concurrency `64`, output tok/s `9027.43`, TTFT p95 `0.3053s`
