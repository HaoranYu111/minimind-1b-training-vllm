# DeepSpeed 续训 OOM 归因与补救方案

## 背景

DeepSpeed ZeRO-2 预训练脚本从 `step50000` checkpoint 恢复，并启用 `--compile_model` 后，在 forward 过程中触发 CUDA OOM：

```text
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 100.00 MiB.
```

OOM 发生在 Inductor 编译产物中申请如下张量时：

```text
empty_strided_cuda((8, 1024, 6400), ..., torch.bfloat16)
```

这个形状对应训练阶段的 logits：

```text
[micro_batch, max_seq_len, vocab_size] = [8, 1024, 6400]
```

bf16 下该张量大小约为：

```text
8 * 1024 * 6400 * 2 bytes = 104,857,600 bytes = 100 MiB
```

## 归因

这次 OOM 不是由某条训练数据突然变长导致的。

`PretrainDataset` 会将每条样本固定 pad/truncate 到 `max_seq_len`：

```python
tokens = tokenizer(..., max_length=self.max_length - 2, truncation=True).input_ids
input_ids = tokens + [pad_token_id] * (self.max_length - len(tokens))
```

因此每个 micro batch 的输入形状恒定为：

```text
[8, 1024]
```

真正的问题是原训练配置显存余量极薄。历史日志显示，训练到 `step50000` 附近时显存已经接近打满：

```text
rank0_memory_allocated_GB: 24.4328
rank0_memory_reserved_GB: 24.5597
```

恢复 checkpoint 后继续启用 `torch.compile`，会带来一些额外或不同的显存压力：

- DeepSpeed 恢复 optimizer、scheduler、ZeRO-2 optimizer 分片状态时会改变 allocator 状态。
- `torch.compile` / Inductor 会重新编译当前 shape 的图，并可能引入 kernel workspace、缓存和不同的中间张量生命周期。
- CUDA allocator 的分配顺序和碎片状态会变化。
- 原本只剩几十到一百多 MiB 的余量，无法再满足一次约 `100 MiB` 的连续 logits 分配。

所以 checkpoint 恢复不是根因，根因是：

```text
原配置已经贴近显存上限，恢复 + compile 改变了内存分配时序和峰值，使问题暴露出来。
```

## 不优先采用的方案

### 降低 max_seq_len

降低 `max_seq_len` 确实可以减少显存，但会破坏续训口径：

- 每个 optimizer step 的 token 数会变。
- `tokens_per_opt_step = micro_bs * max_seq_len * world_size * grad_accum` 会变。
- 数据 skip 逻辑和训练 token 进度解释会变。
- MFU、吞吐、loss 曲线的统计口径会变。

因此不适合作为保持前 `50000` step 逻辑连续性的首选方案。

### 降低 micro batch

例如将：

```json
"train_micro_batch_size_per_gpu": 8,
"gradient_accumulation_steps": 8
```

改成：

```json
"train_micro_batch_size_per_gpu": 4,
"gradient_accumulation_steps": 16
```

可以保持每个 optimizer step 的 token 数不变：

```text
4 * 1024 * 2 * 16 = 131072
```

但会增加 micro step 数量，训练吞吐可能下降明显。因此如果希望保留 `micro_batch=8` 的速度，也不是首选。

### 关闭 torch.compile

关闭 `--compile_model` 可以减少编译器相关显存压力，但会损失编译带来的速度收益，不符合当前目标。

## 采用的补救方案：分块计算 lm_head + cross_entropy

最终采用的方案是保留：

- `--compile_model`
- `micro_batch_size_per_gpu=8`
- `max_seq_len=1024`
- `gradient_accumulation_steps=8`
- 每个 optimizer step 的 token 数不变

只将训练阶段的 `lm_head + cross_entropy` 按序列维度分块计算。

原始方式一次性生成完整 logits：

```text
[8, 1024, 6400] ~= 100 MiB
```

设置：

```bash
--loss_chunk_size 256
```

后，每次只生成：

```text
[8, 256, 6400] ~= 25 MiB
```

因此 logits 的单次峰值连续分配压力从约 `100 MiB` 降到约 `25 MiB`，直接减少约：

```text
100 MiB - 25 MiB = 75 MiB
```

实际峰值节省可能在 `75 MiB` 到 `100+ MiB` 之间，取决于 Inductor 对 `cross_entropy`、临时 buffer 和 autograd 保存张量的规划。

## 数学等价性

原始 loss 是对所有有效 token 一次性求 mean：

```python
loss = F.cross_entropy(
    logits[..., :-1, :].contiguous().view(-1, vocab_size),
    labels[..., 1:].contiguous().view(-1),
    ignore_index=-100,
)
```

分块版本对每个 chunk 求 `sum`，最后除以总有效 token 数：

```python
loss_sum = 0
valid_tokens = 0

for chunk in chunks:
    loss_sum += F.cross_entropy(..., reduction="sum", ignore_index=-100)
    valid_tokens += chunk_labels.ne(-100).sum()

loss = loss_sum / valid_tokens
```

数学上等价于原始 mean loss。区别只是浮点累加顺序不同，误差极小。小模型验证中 full loss 与 chunked loss 的差值为：

```text
abs_diff = 0.0
```

## 代价

该方案的代价主要包括：

1. `lm_head + cross_entropy` 从一次计算变成多次计算，例如 `1024 / 256 = 4` 次。
2. kernel launch、图中节点和 loss 累加操作略有增加。
3. `torch.compile` 首次编译的图会稍复杂。
4. 浮点累加顺序与原始实现不同，但数学口径等价。
5. 训练时如果启用 `loss_chunk_size > 0`，返回对象中的 `logits=None`，因为训练只需要 loss；推理和 `generate` 不受影响。

整体上，这个代价通常小于关闭 `torch.compile` 或降低 micro batch，因为 Transformer blocks 仍是主要计算开销，`lm_head + CE` 只是训练 forward 的一部分。

## 推荐参数

默认推荐：

```bash
--loss_chunk_size 256
```

如果仍然 OOM，可以进一步降低：

```bash
--loss_chunk_size 128
```

更小的 chunk 会继续降低 logits 峰值显存，但会带来更多分块次数和更高调度开销。

## 面试回答版本

可以这样回答：

> 这次 OOM 的根因不是训练数据突然变长，因为数据集会固定 pad/truncate 到 `max_seq_len=1024`。OOM 点发生在申请 logits：`[8, 1024, 6400]` 的 bf16 张量，约 `100 MiB`。历史日志显示训练到 `step50000` 时显存已经接近打满，恢复 checkpoint 后叠加 `torch.compile` 的重新编译、Inductor workspace、CUDA allocator 分配顺序变化和 DeepSpeed 状态恢复，导致原本几十 MiB 的余量不够了。

补救措施可以这样说：

> 我没有降低 `max_seq_len`，也没有降低 micro batch，因为那会改变训练 token 口径或吞吐。我的补救是把训练阶段的 `lm_head + cross_entropy` 按序列维度分块计算，比如 `loss_chunk_size=256`。这样 batch、seq_len、optimizer step、tokens_per_step 都不变，loss 数学等价，但 logits 的单次峰值申请从 `[8, 1024, 6400]` 降到 `[8, 256, 6400]`，约从 `100 MiB` 降到 `25 MiB`，释放约 `75 MiB` 的连续显存压力。

代价可以这样说：

> 代价是 `lm_head + CE` 被拆成多次计算，kernel launch 和编译图复杂度略增，速度可能小幅下降；但相比关闭 `torch.compile` 或减小 micro batch，这个代价更小，而且不破坏续训逻辑连续性。

