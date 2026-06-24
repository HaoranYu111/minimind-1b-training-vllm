import json
from tqdm import tqdm
from transformers import AutoTokenizer

tokenizer_path = "../model"
data_path = "../dataset/pretrain_t2t_mini.jsonl"
text_key = "text"
batch_size = 1024

tokenizer = AutoTokenizer.from_pretrained(
    tokenizer_path,
    use_fast=True,
)

total_tokens = 0
num_samples = 0
batch_texts = []

def count_batch(texts):
    enc = tokenizer(
        texts,
        add_special_tokens=False,
        padding=False,
        truncation=False,
    )
    return sum(len(ids) for ids in enc["input_ids"])

with open(data_path, "r", encoding="utf-8") as f:
    for line in tqdm(f):
        obj = json.loads(line)
        batch_texts.append(obj[text_key])

        if len(batch_texts) >= batch_size:
            total_tokens += count_batch(batch_texts)
            num_samples += len(batch_texts)
            batch_texts.clear()

if batch_texts:
    total_tokens += count_batch(batch_texts)
    num_samples += len(batch_texts)

print(f"samples: {num_samples}")
print(f"total tokens: {total_tokens}")
print(f"B tokens: {total_tokens / 1e9:.3f}B")
print(f"avg tokens/sample: {total_tokens / num_samples:.2f}")