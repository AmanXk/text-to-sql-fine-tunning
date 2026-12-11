# Text-to-SQL with QLoRA: does fine-tuning a small model help?

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AmanXk/text2sql-qlora/blob/main/text2sql_qlora.ipynb)

Fine-tuned `Qwen2.5-Coder-1.5B-Instruct` with QLoRA on Spider and compared it against the base model using **execution accuracy** on 200 held-out dev questions.

**Short answer:** a small, statistically inconclusive gain (+3 points). The more interesting finding is _where_ the model still fails: almost all invalid SQL comes from using a column from the wrong table (schema linking).

<!-- Add after deploying:
Demo: https://huggingface.co/spaces/<username>/<space-name>
Adapter: https://huggingface.co/<username>/qwen2.5-coder-1.5b-text2sql-qlora
-->

## Results

| Metric (200 Spider dev questions) | Base  | QLoRA fine-tuned |
| --------------------------------- | ----- | ---------------- |
| Execution accuracy                | 55.0% | 58.0%            |
| Invalid / non-executable SQL      | 24.5% | 22.5%            |

Paired comparison on the same 200 questions: fine-tuning fixed **18** questions and broke **12** (net +6). An exact McNemar test gives p ≈ 0.36, so the improvement is **not statistically significant** at n=200. The 95% confidence interval on each accuracy is roughly +/-7 points.

| Training detail      | Value                                            |
| -------------------- | ------------------------------------------------ |
| Training examples    | 2,742 (Spider train, filtered to <= 1024 tokens) |
| Epochs               | 1 (172 optimizer steps, effective batch 16)      |
| Training time        | 148.8 min on a Colab Tesla T4                    |
| LoRA adapter size    | 73.9 MB (fp32)                                   |
| Peak GPU memory      | 12.52 GB                                         |
| Trainable parameters | 18.46M (1.18% of 1.56B)                          |
| Training loss        | 0.238 (step 20) -> 0.151 (step 160)              |

## Method

- **Data:** Spider train for fine-tuning; 200 questions sampled from the dev split (seed 42) for evaluation. Dev databases are not seen during training.
- **Prompt:** system instruction + SQLite `CREATE TABLE` schema + question; the model replies with SQL only. The same prompt is used for base and fine-tuned evaluation.
- **QLoRA:** 4-bit NF4 with double quantization, LoRA r=16, alpha=32, dropout 0.05 on all attention and MLP projections, LR 2e-4 with cosine schedule, loss on SQL tokens only.
- **Evaluation:** greedy decoding. Predicted and gold SQL are both executed on the real SQLite database (read-only, 10 s timeout). A prediction is correct if the result sets match (order-sensitive only when the gold query has `ORDER BY`).

## Error analysis

Of the 45 invalid predictions from the fine-tuned model, **42 are `no such column`** and 3 are `no such table`. The SQL is usually well-formed but references a column that does not exist in the table it was taken from. Examples (first five invalid predictions, not a random sample):

| #   | Question (short)                                 | Failure type           | What went wrong                                                            |
| --- | ------------------------------------------------ | ---------------------- | -------------------------------------------------------------------------- |
| 1   | Models lighter than 3500, not built by Ford      | Wrong table for column | `Maker` taken from `cars_data` (T1), but it lives in another table         |
| 2   | Avg. life expectancy of African republics        | Wrong table for column | `lifeexpectancy` requested from `countrylanguage` (T2); it is in `country` |
| 3   | Official language where head of state is Beatrix | Wrong table for column | `Language` requested from `country` (T1); it is in `countrylanguage`       |
| 4   | Templates not used by any document               | Wrong join keys        | Joined `paragraphs.document_id` to `templates.template_id`                 |
| 5   | Teacher names and courses, sorted by teacher     | Wrong table for column | `Name` requested from `course_arrange`, which has no such column           |

The model also reproduces Spider's alias style (`AS T1 JOIN ... AS T2`, double-spaced `=`), so fine-tuning clearly taught the _format_ of Spider queries, but not reliable table-to-column mapping. A 1.5B model with a short training run seems limited on schema linking.

## Repository contents

| File                   | Purpose                                                                                              |
| ---------------------- | ---------------------------------------------------------------------------------------------------- |
| `text2sql_qlora.ipynb` | Full pipeline: data download, base evaluation, QLoRA training, fine-tuned evaluation, error analysis |
| `requirements.txt`     | Python dependencies                                                                                  |

## Reproduce

1. Open `text2sql_qlora.ipynb` in Google Colab (badge above) or Kaggle with a GPU runtime (T4 is enough).
2. Run the cells in order. Spider databases are downloaded automatically; if the download fails, get `spider.zip` from the [official Spider page](https://yale-lily.github.io/spider) and upload it to the runtime.
3. The notebook writes `results.json`, `failures.json` and the `qlora_adapter/` folder.

Training took about 2.5 hours on a free Colab T4 with 2.7k examples. Reduce `N_TRAIN` in the config cell for a faster run.

## Limitations

- n=200 evaluation: differences of a few points are within noise (see the McNemar result above).
- A single training run and one seed; no variance across seeds.
- Result-set matching can mark equivalent queries wrong (e.g. different column order).
- Spider is clean and academic; messy real-world schemas will be harder.
- The base model already scores 55%, which leaves limited headroom, and Spider-style data may be partly familiar to code models.

## Ideas to improve

- Execution-guided decoding (generate several candidates, keep the first that executes), applied to both models for a fair comparison.
- Larger model (3B), more epochs, or schema-aware prompting (column types and sample values).
