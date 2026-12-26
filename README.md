# keyaudit

Find wrong answer keys in multiple-choice LLM benchmarks from the predictions of many models, and get a ranked review queue with a proposed key for each item.

## The problem

Multiple-choice benchmarks carry key errors, and the strongest models are penalised for answering them correctly. MMLU-Redux estimated that 6.49% of MMLU questions contain errors ([Gema et al.](https://arxiv.org/abs/2406.04127)). MMLU-Pro has also had keys corrected since release: the run files in its own repository were produced on different copies of the dataset, and the later copies move 53 keys to a different option ([TIGER-AI-Lab/MMLU-Pro](https://github.com/TIGER-AI-Lab/MMLU-Pro)). Recent work shows that disagreement among strong models is the cheapest signal for finding bad items ([Fantastic Bugs, NeurIPS 2025](https://arxiv.org/abs/2511.16842)). It also shows the risk: better models tend to make the same mistakes, so a shared misconception can look like a wrong key ([Taught Alike, Graded Alike](https://arxiv.org/abs/2612.02380)).

Most teams already have the input for this check: per-item predictions from several models. What they lack is a tool that turns those predictions into a review queue. It should weigh models by accuracy, not only by count, and it should propose which option the key probably should have been. It should also say how scores and ranks change once flagged items are removed.

## How it works

1. **Latent truth, one accuracy per model.** The true answer to each item is a hidden variable. Each model has one accuracy parameter, and its wrong answers are spread over the other options (a one-coin [Dawid-Skene](https://doi.org/10.2307/2346806) model). The published key has a prior: it is right with probability `1 - eps`. EM alternates between the posterior over each item's true answer and the model accuracies and `eps` that those posteriors imply.
2. **Tempered evidence.** LLMs share training data and make correlated mistakes. Each model therefore counts as `--temperature` (default 0.3) of an independent vote, so 40 small models cannot outvote the evidence.
3. **Frontier rule.** An item is `suspect` only when the posterior favours another option (p ≥ 0.5) **and** at least 80% of the parsed votes of the 10 most accurate models back that same option. An item is `contested` when the posterior and a frontier majority favour another option but the 80% bar is not met. Everything else is `ok`, or `low_coverage` if it has fewer than 5 parsed votes.
4. **Ranking and evidence.** The queue is ranked by the log-odds of the best alternative over the key. Each row shows the vote counts and the frontier votes. The JSON report adds option-level discrimination: the correlation between choosing an option and the model's accuracy on the other items.
5. **Rescoring.** `rescore` reports each model's accuracy under the published key, with suspect items removed, and with the proposed keys, plus the rank changes.

Unparsed predictions are not counted as votes for or against any option. `rescore` counts them as wrong, as most harnesses do.

## Results on MMLU-Pro

Data: the 48 run files in `eval_results/` of the MMLU-Pro repository. Meta-Llama-3-70B-Instruct was run on an earlier copy with different question ids, so it is skipped, which leaves 47 runs over 12,032 questions. The published key is the v1 copy (the Llama-2-7b run). Predictions from runs on later copies are realigned to v1 by option text (160 predictions realigned). Reproduce with `benchmarks/mmlu_pro.py`; the run takes about 8 s on one CPU core.

**Audit of the v1 key** (defaults):

| | items |
|---|---:|
| suspect | 653 (5.4%) |
| contested | 513 |
| low_coverage | 5 |
| ok | 10,861 |

**Check against the maintainers' own corrections.** Later copies of the dataset changed 53 v1 keys to another existing option. keyaudit, which sees only predictions, flags 40 of them as `suspect` and 6 as `contested`, and its proposed key matches the maintainers' new key for 38 of the 40.

| frontier models voting for one non-key option | items | of which corrected by maintainers |
|---|---:|---:|
| 10 of 10 | 222 | 19 |
| 8–9 of 10 | 430 | 21 |
| 6–7 of 10 | 479 | 6 |

The maintainers corrected only a small share of the items that the strongest models reject. To find out what the rest are, I reviewed 40 suspect items by hand (one reviewer, not a domain expert panel; verdicts and notes in `benchmarks/manual_review.csv`):

| sample (excluding items the maintainers corrected) | key wrong | flawed item (0 or 2+ correct options) | key defensible | could not judge |
|---|---:|---:|---:|---:|
| top 20 of the ranked queue | 12 | 3 | 4 | 1 |
| 20 drawn at random from the 653 | 5 | 4 | 6 | 5 |

Examples of wrong keys at the top of the queue: "In which position does a patient lie face down?" is keyed *Erect*, and all 47 runs answer *Prone*. "Beats result from sound ..." is keyed *refraction*, and all 47 answer *interference*. The defensible cases show why a person must review the queue. On a dry-ice question the key counts the air already in the "empty" bottle and the models do not. On a Douglass item the key follows the AP-history framing.

**Synthetic check.** `keyaudit inject` flipped 120 random v1 keys (seed 0). 79 were flagged `suspect` and 17 `contested`. For 74 of the 79, the proposed key is the original key.

**Impact on scores.** 412 of Gemini 3.1 Pro's 1,071 disagreements with the v1 key fall on the 653 suspect items. With suspect items removed, its accuracy goes from 91.09% to 94.20%. For Claude 3.5 Sonnet (Oct 2024) it goes from 77.44% to 81.71%. Ranks are stable at the top: under the proposed keys, 6 of 47 models change rank, by at most 2 places.

## Install

```bash
pip install git+https://github.com/hassaanop-commits/keyaudit
```

Python 3.10+, no runtime dependencies.

## Usage

Inputs:

- **Items:** JSONL, JSON or CSV with `id` and `key` (a letter). `n_options` or `options` is optional; `question` and `category` are used in reports.
- **Predictions:** long format with `model,id,pred` rows (JSONL or CSV), or a wide CSV with an `id` column and one column per model. Empty values, `None` and out-of-range letters count as unparsed.

```console
$ keyaudit audit --items examples/items.jsonl --preds examples/predictions.csv --frontier 5
items: 30   models: 12   frontier: claude-3.5-sonnet-1022, gpt-4o-0806, gemini-1.5-pro-002, gemini-3.1-pro, claude-3-opus ...
suspect: 8   contested: 0   low_coverage: 0   ok: 22

      id  status    key -> prop p_wrong  frontier  votes (* = key)
   11578  suspect     I -> C      1.000       5/5  C:12  [engineering]
    2031  suspect     E -> B      1.000       5/5  B:12  [psychology]
    4687  suspect     A -> D      1.000       5/5  D:12  [history]
    6224  suspect     B -> D      1.000       5/5  D:12  [health]
    9547  suspect     B -> G      1.000       5/5  G:12  [physics]
    2862  suspect     H -> J      1.000       5/5  J:11 A:1  [biology]
    4800  suspect     I -> J      0.961       5/5  J:8 I*:3  [history]
    4649  suspect     H -> A      0.867       4/5  A:7 H*:3 B:1  [chemistry]
```

The example is a 30-question MMLU-Pro excerpt with predictions from 12 of the runs. Two of its eight suspects, 4687 and 4649, are cases where my review found the key defensible.

```console
$ keyaudit rescore --items examples/items.jsonl --preds examples/predictions.csv --frontier 5 --top 5
flagged items removed or re-keyed: 8 (suspect)
model                                    published w/o flagged proposed  rank
claude-3.5-sonnet-1022                      70.00%      95.45%   96.67%   1 ->  1
gemini-3.1-pro                              70.00%      90.91%   90.00%   2 ->  5 (-3)
gemini-1.5-pro-002                          66.67%      90.91%   93.33%   3 ->  2 (+1)
gpt-4o-0806                                 66.67%      90.91%   93.33%   4 ->  3 (+1)
claude-3-opus                               63.33%      86.36%   90.00%   5 ->  4 (+1)
```

Other commands and options:

```bash
keyaudit audit ... --json report.json --csv review_queue.csv   # full report + spreadsheet queue with option texts
keyaudit audit ... --fail-on 0                                 # exit 1 if any item is suspect (CI gate for a new benchmark)
keyaudit import-mmlu-pro runs/model_outputs_* --out data/      # MMLU-Pro result files -> items.jsonl + predictions.jsonl
keyaudit inject --items items.jsonl --count 100 --out flipped.jsonl --truth truth.json
keyaudit audit --items flipped.jsonl --preds preds.csv --truth truth.json   # recall on known errors
```

Library:

```python
from keyaudit import audit, load_items, load_predictions

items = load_items("items.jsonl")
preds = load_predictions("predictions.csv")
result = audit(items, preds, temperature=0.3, frontier=10, frontier_agreement=0.8)
for r in result.flagged("suspect")[:10]:
    print(r.id, r.key, "->", r.best, round(r.p_key_wrong, 3), r.frontier_votes)
```

## Limits

- **It finds disagreement, not truth.** A suspect item is one that the strongest models reject. In the random sample, 6 of 20 suspect keys were defensible. Use the queue for review; do not re-key from it automatically.
- **Correlated models.** Runs of the same model under different prompts (MMLU-Pro has three Claude 3.5 Sonnet runs) count as separate frontier votes. Deduplicate near-identical runs, or lower `--temperature`, when your pool has many of them.
- **It needs a strong pool.** With only weak models, hard items and wrong keys look alike. The frontier rule needs at least a few models well above chance.
- **Items with no correct option, or with several**, show up as suspect or contested, but the proposed key is then just the most popular option.
- **The `eps` estimate is not a key error rate.** On MMLU-Pro, EM puts it near 17%, because hard items violate the uniform-error assumption. The counts above, checked by hand, are the numbers to use.
- Calibration (temperature 0.3, frontier 10, agreement 0.8) was chosen on synthetic flips and MMLU-Pro, not on a second benchmark.

## References

- Gema et al., *Are We Done with MMLU?* (MMLU-Redux), NAACL 2025. https://arxiv.org/abs/2406.04127
- Truong et al., *Fantastic Bugs and Where to Find Them in AI Benchmarks*, NeurIPS 2025. https://arxiv.org/abs/2511.16842
- *Taught Alike, Graded Alike: Why Better Models Make the Same Mistakes*, 2026. https://arxiv.org/abs/2612.02380
- Wang et al., *MMLU-Pro*, NeurIPS 2024 Datasets and Benchmarks. https://arxiv.org/abs/2406.01574 — run files: https://github.com/TIGER-AI-Lab/MMLU-Pro
- Dawid and Skene, *Maximum Likelihood Estimation of Observer Error-Rates Using the EM Algorithm*, JRSS C, 1979.

The example excerpt in `examples/` contains 30 MMLU-Pro questions with model predictions from the MMLU-Pro repository (Apache-2.0), used for demonstration.

## License

MIT © 2026 Muhammad Hassaan
