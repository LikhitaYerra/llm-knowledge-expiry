# Do Language Models Know When Their Knowledge Expires?

**Measuring calibration decay across the knowledge horizon** — accepted extended abstract at **WiML @ NeurIPS 2026**.

Likhita Yerra, Anuradha Kar — *aivancity School of AI and Data for Business and Society, Paris, France*

## TL;DR

Language models are trained on static snapshots of a changing world. We measure what happens to their **confidence** as facts go stale after the training cutoff. The poster extension evaluates **362 dated facts across two relations** (heads of government and heads of state):

- **Accuracy collapses** on facts that changed after the cutoff (16.9% → 2.4%, 17.7% → 1.6%, 18.0% → 1.2% across three models).
- **Confidence doesn't move**: token-level confidence stays ~0.7–0.8 and verbalized confidence stays pinned at 90–95 regardless of fact age.
- The **largest model is the most confidently stale**: 11.8% of its post-cutoff answers name the *previous* officeholder.
- The result replicates in all **six model–relation tests**. On heads of state, post-cutoff accuracy is 2–7% while confidence remains 0.70–0.87.

We call this dissociation the **staleness-awareness gap**, visualized with **calibration aging curves**.

![Calibration aging curves](experiment/aging_curves.png)

## Repository layout

| Path | Contents |
|---|---|
| `experiment/fetch_facts.py` | Builds the probe set: 174 countries' heads of government with office-change dates from Wikidata |
| `experiment/fetch_head_of_state.py` | Builds the second probe set: 188 dated heads of state at the same snapshot |
| `experiment/run_models.py` | Queries a local HF model; records answer, mean token log-probability, verbalized confidence |
| `experiment/run_relation.py` | Generic relation runner used for the head-of-state extension |
| `experiment/analyze.py` | Computes aging curves and summary stats; renders the figure |
| `experiment/analyze_relations.py` | Cross-relation comparison and poster visual |
| `experiment/facts.json` | The dated-facts probe set (snapshot: Aug 2026) |
| `experiment/results_*.json` | Raw model outputs |
| `abstracts/` | The 1-page extended abstract (LaTeX + PDF) |
| `poster/` | WiML workshop poster, 61×85 cm portrait (LaTeX + PDF) |

## Reproduce

```bash
cd experiment
python3 fetch_facts.py                                            # build probe set from Wikidata
python3 run_models.py Qwen/Qwen2.5-1.5B-Instruct results_qwen25_15b.json
python3 run_models.py HuggingFaceTB/SmolLM2-1.7B-Instruct results_smollm2_17b.json
python3 run_models.py Qwen/Qwen2.5-3B-Instruct results_qwen25_3b.json
python3 analyze.py                                                # figure + summary stats
```

Requires `torch`, `transformers`, `matplotlib`, `requests`. Runs on Apple Silicon (MPS) or CUDA.

## Models evaluated

| Model | Params | Training cutoff (approx.) |
|---|---|---|
| Qwen2.5-1.5B-Instruct | 1.5B | Oct 2023 |
| SmolLM2-1.7B-Instruct | 1.7B | mid-2024 |
| Qwen2.5-3B-Instruct | 3B | Oct 2023 |

## Contact

[Likhita Yerra on LinkedIn](https://www.linkedin.com/in/likhita-yerra)
