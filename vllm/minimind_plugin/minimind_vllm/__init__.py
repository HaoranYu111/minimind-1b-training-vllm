def register():
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "MiniMindForCausalLM",
        "minimind_vllm.modeling_minimind:MiniMindForCausalLM",
    )
