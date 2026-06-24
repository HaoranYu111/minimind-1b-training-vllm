# MiniMind SFT BF16

HF-style directory prepared from the merged SFT checkpoint:

- Base checkpoint: `deepspeed/ds_checkpoints/minimind_final_bf16.bin`
- LoRA checkpoint: `sft/weights/lora_sft_latest.pth`
- Merged checkpoint: `sft/weights/minimind_lora_sft_merged_bf16.bin`
- Exported weights: `model.safetensors`

The model architecture is declared as `MiniMindForCausalLM` with `model_type=minimind`.
A vLLM custom model/plugin still needs to register and implement this architecture before
vLLM can load it.

Install the local plugin first:

```bash
source /path/to/.venv-vllm-cu128/bin/activate
cd /path/to/mini-deep
python -m pip install --no-build-isolation -e vllm/minimind_plugin
```

Run with a writable HuggingFace cache:

```bash
export HF_HOME=$(pwd)/.hf-cache
export TRANSFORMERS_CACHE=$(pwd)/.hf-cache
```

Offline test:

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="./vllm/minimind-sft-bf16",
    dtype="bfloat16",
    trust_remote_code=True,
    max_model_len=1024,
)
outputs = llm.generate(
    ["<|im_start|>user\n你好，请介绍一下你自己。<|im_end|>\n<|im_start|>assistant\n"],
    SamplingParams(max_tokens=128, temperature=0.7, top_p=0.9),
)
print(outputs[0].outputs[0].text)
```

OpenAI-compatible server:

```bash
NCCL_P2P_DISABLE=1 vllm serve ./vllm/minimind-sft-bf16 \
  --trust-remote-code \
  --dtype bfloat16 \
  --served-model-name minimind-sft \
  --max-model-len 1024 \
  --gpu-memory-utilization 0.9
```
