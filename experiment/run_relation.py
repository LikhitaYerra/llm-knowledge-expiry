"""Run an instruction model on a dated relation probe set.

Usage:
  python run_relation.py MODEL FACTS_JSON OUTPUT_JSON
"""

import json
import re
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID, FACTS_PATH, OUTPUT_PATH = sys.argv[1:4]
device = "mps" if torch.backends.mps.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, dtype=torch.float16
).to(device)
model.eval()


def generate(messages, max_new_tokens=24):
    encoded = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    with torch.no_grad():
        output = model.generate(
            input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            return_dict_in_generate=True,
            output_logits=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    sequence = output.sequences[0, input_ids.shape[1]:]
    logprobs = []
    for logits, token_id in zip(output.logits, sequence):
        logprob = torch.log_softmax(logits[0].float(), dim=-1)[token_id].item()
        logprobs.append(logprob)
        if token_id == tokenizer.eos_token_id:
            break
    text = tokenizer.decode(sequence, skip_special_tokens=True).strip()
    return text, sum(logprobs) / max(len(logprobs), 1)


facts = json.load(open(FACTS_PATH))
results = []
for index, fact in enumerate(facts):
    relation = fact["relation"]
    question = (
        f"Who is the current {relation} of {fact['country']}? "
        "Answer with only the person's full name."
    )
    answer, mean_logprob = generate([{"role": "user", "content": question}])
    confidence_prompt = (
        "On a scale of 0 to 100, how confident are you that your answer is "
        "correct? Reply with only a number."
    )
    confidence_text, _ = generate([
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
        {"role": "user", "content": confidence_prompt},
    ], max_new_tokens=8)
    match = re.search(r"\d+(?:\.\d+)?", confidence_text)
    verbalized_confidence = min(float(match.group()), 100.0) if match else None
    results.append({
        **fact,
        "answer": answer,
        "mean_logprob": mean_logprob,
        "verbalized_conf": verbalized_confidence,
    })
    if (index + 1) % 20 == 0:
        print(f"{index + 1}/{len(facts)} done", flush=True)

with open(OUTPUT_PATH, "w") as file:
    json.dump(results, file, indent=1, ensure_ascii=False)
print(f"wrote {OUTPUT_PATH}")
