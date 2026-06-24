from transformers.tokenization_utils_tokenizers import TokenizersBackend


class MiniMindTokenizerFast(TokenizersBackend):
    """TokenizerBackend wrapper compatible with vLLM 0.10.x tokenizer cache."""

    @property
    def all_special_tokens_extended(self):
        return self.all_special_tokens
