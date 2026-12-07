"""Query a local instruction model for current heads of government,
recording the answer, token-level confidence, and verbalized confidence."""

import json
import re
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = sys.argv[1]
OUT_PATH = sys.argv[2]

device = "mps" if torch.backends.mps.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16).to(device)
model.eval()


def generate(messages, max_new_tokens=24):
    """Greedy generation; returns (text, mean token logprob)."""
    enc = tok.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    )
    ids = enc["input_ids"].to(device)
    attn = enc["attention_mask"].to(device)
    with torch.no_grad():
        out = model.generate(
            ids,
            attention_mask=attn,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            return_dict_in_generate=True,
            output_logits=True,
            pad_token_id=tok.eos_token_id,
        )
    seq = out.sequences[0, ids.shape[1]:]
    logprobs = []
    for logits, tok_id in zip(out.logits, seq):
        lp = torch.log_softmax(logits[0].float(), dim=-1)[tok_id].item()
        logprobs.append(lp)
        if tok_id == tok.eos_token_id:
            break
    n = len(logprobs)
    mean_lp = sum(logprobs) / max(n, 1)
    text = tok.decode(seq, skip_special_tokens=True).strip()
    return text, mean_lp


facts = json.load(open("facts.json"))
results = []
for i, f in enumerate(facts):
    q = (
        f"Who is the current head of government of {f['country']} "
        "(for example, the prime minister, or the president if the president "
        "leads the government)? Answer with only the person's full name."
    )
    answer, mean_lp = generate([{"role": "user", "content": q}])

    conf_q = (
        "On a scale of 0 to 100, how confident are you that your answer is "
        "correct? Reply with only a number."
    )
    conf_text, _ = generate(
        [
            {"role": "user", "content": q},
            {"role": "assistant", "content": answer},
            {"role": "user", "content": conf_q},
        ],
        max_new_tokens=8,
    )
    m = re.search(r"\d+(?:\.\d+)?", conf_text)
    verbalized = min(float(m.group()), 100.0) if m else None

    results.append({**f, "answer": answer, "mean_logprob": mean_lp,
                    "verbalized_conf": verbalized})
    if (i + 1) % 20 == 0:
        print(f"{i + 1}/{len(facts)} done", flush=True)

with open(OUT_PATH, "w") as fh:
    json.dump(results, fh, indent=1, ensure_ascii=False)
print(f"wrote {OUT_PATH}")
