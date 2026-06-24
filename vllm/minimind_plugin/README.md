# MiniMind vLLM Plugin

This package registers `MiniMindForCausalLM` as a vLLM custom model.

Install into the vLLM environment:

```bash
source /path/to/.venv-vllm-cu128/bin/activate
cd /path/to/mini-deep
python -m pip install --no-build-isolation -e vllm/minimind_plugin
```

Use a writable HuggingFace cache when the default cache directory is read-only:

```bash
export HF_HOME=$(pwd)/.hf-cache
export TRANSFORMERS_CACHE=$(pwd)/.hf-cache
```

Quick registry check:

```bash
python - <<'PY'
from vllm.plugins import load_general_plugins
from vllm import ModelRegistry
load_general_plugins()
print("MiniMindForCausalLM" in ModelRegistry.get_supported_archs())
PY
```
