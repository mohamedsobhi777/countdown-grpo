# Countdown GRPO

Direct reinforcement learning on [`Qwen/Qwen3.5-0.8B-Base`](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base)
for the Countdown arithmetic game using [`Jiayi-Pan/Countdown-Tasks-3to4`](https://huggingface.co/datasets/Jiayi-Pan/Countdown-Tasks-3to4).
No supervised fine-tuning stage. Built with BF16 LoRA (rank 16) and Hugging Face TRL's GRPO trainer to fit on a single 16 GB GPU.

- [Technical report (PDF)](report/main.pdf) · [Overleaf](https://www.overleaf.com/project/6aca3d97baaac8402a980db8)
- [Study ledger](docs/study-ledger.md)
- [Weights & Biases workspace](https://wandb.ai/mohamedsobhi777/countdown-grpo/workspace)

## Key Findings

### 1. A small validity bonus hurts accuracy

Across three training seeds evaluated greedily on the same 256 held-out puzzles (256-token cap), pure binary correctness reward substantially outperformed adding a `+0.05` bonus for syntactically valid-but-wrong expressions:

| Method | Seed 42 | Seed 43 | Seed 44 | Mean accuracy |
| --- | ---: | ---: | ---: | ---: |
| Base model | — | — | — | 0.0% (0/256) |
| **Binary reward** (`1` correct, `0` otherwise) | 80/256 (31.2%) | 13/256 (5.1%) | 84/256 (32.8%) | **23.0%** |
| **Shaped reward** (`+0.05` valid-but-wrong) | 1/256 (0.4%) | 19/256 (7.4%) | 24/256 (9.4%) | **5.7%** |

- Shaping was worse on two of three seeds (−30.9 and −23.4 pp) and slightly better only on seed 43 (+2.3 pp), where binary training started late.
- Every shaped checkpoint converged on short, never-truncated, valid expressions that were mostly wrong (231–255 of 256) — the validity bonus became the easier target.

![Controlled reward comparison](results/study/controlled-local/controlled-seed-comparison.png)

[Full controlled study results](results/study/controlled-local/README.md)

### 2. How the bonus takes over early

Re-evaluating checkpoints at steps 50–300 across all six runs shows that shaped runs did not learn and then collapse — they locked onto the validity bonus almost immediately:

- By steps 50–100, **89–100%** of held-out answers from shaped runs were valid-but-wrong, and accuracy stayed flat for the rest of training while binary runs kept climbing (e.g., seed 44: 14 → 84 solves).
- Binary seed 43 received no nonzero reward (and therefore zero gradient) for its first 76 steps; its step-50 weights were identical to the base model, and it was still improving at step 300.

![Checkpoint trajectory](results/study/checkpoint-trajectory/checkpoint-trajectory.png)

[Full checkpoint trajectory analysis](results/study/checkpoint-trajectory/README.md)

### 3. Pilot, output budgets, and generalization

- **Original pilot:** A 300-step binary GRPO run (seed 42) raised greedy exact-solve accuracy from **0/256 (0.0%)** to **85/256 (33.2%)** ([report & learning curve](results/2026-09-14/README.md)).
- **Longer output budgets:** Increasing the generation limit from 256 → 512 → 1024 tokens on the pilot adapter solved **85, 86, and 86** of 256 puzzles while increasing evaluation runtime 3.85× ([budget study](results/study/budgets/README.md)).
- **Generalization & arity transfer:** On frozen evaluation suites, the mixed-arity pilot solved **57.0%** of 3-number puzzles vs **16.0%** of 4-number puzzles ([pilot suites](results/study/generalization-pilot/README.md)). Across three seeds, models trained only on 3-number puzzles averaged **57.3% ± 5.5 pp** on 3-number puzzles vs **11.3% ± 3.1 pp** on 4-number puzzles ([transfer study](results/study/transfer/README.md)).

### Example output

Numbers: `[67, 54, 98, 19]`, target: `66`.

**Before GRPO:**
```text
(67 - 54) * (98 / 19) = 66
```

**After GRPO:**
```text
(98 - 67) = 31
31 + 54 = 85
85 - 19 = 66

<answer>(98-67)+54-19</answer>
```

## Task, Verifier, and Data Split

- **Format:** Prompts allow scratch work and require a single `<answer>expression</answer>` block.
- **Verifier:** Uses bounded AST evaluation with exact rational arithmetic (no `eval`). Accepts positive integer literals, binary `+ - * /`, and parentheses, requiring each input number to be used exactly once. Rejects target copying, extra/missing numbers, multiple answer blocks, division by zero, powers, and code.
- **Reward:** Default binary reward gives `1.0` for an exact valid solution and `0.0` otherwise. Optional `format_reward` in `[0, 0.1]` rewards valid-but-wrong expressions (disabled by default).
- **Split:** Puzzles are deduplicated by `(target, sorted numbers)` and assigned via seeded SHA-256 hashing so duplicates and number permutations cannot leak between train and the 256-puzzle holdout.

## Setup

Requires Python 3.12, [uv](https://docs.astral.sh/uv/), and a CUDA-capable NVIDIA GPU (16 GB VRAM recommended for training).

```bash
uv sync --locked --extra train
uv run --extra train python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.is_bf16_supported())'
```

Run CPU unit tests and inspect default settings without installing training dependencies:

```bash
uv run countdown-grpo config
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## Running Experiments

Run the full baseline → 300-step GRPO training → final evaluation pipeline with W&B logging (requires `wandb login`):

```bash
uv run --locked --extra train python -u scripts/run_experiment.py
```

Or run individual stages locally (pass `--wandb` to enable logging):

```bash
# Evaluate the base model on the held-out set
uv run --extra train countdown-grpo evaluate --result outputs/baseline.json

# Train for 300 optimizer steps (32 completions/step: 4 puzzles × 8 samples, 256-token cap, LoRA r=16, KL=0)
uv run --extra train countdown-grpo train

# Resume from a saved checkpoint
uv run --extra train countdown-grpo train --resume outputs/countdown/checkpoint-50

# Evaluate the trained LoRA adapter
uv run --extra train countdown-grpo evaluate \
  --adapter outputs/countdown/adapter --result outputs/after.json
```

Training settings can be adjusted in [configs/local.toml](configs/local.toml) or passed via `--config path.toml` (for example, study configs live under [configs/study/](configs/study/)). If GPU memory is tight, reduce `max_completion_length` or `gradient_accumulation_steps` (keeping the effective completion batch divisible by `num_generations`).

## Interactive Demo

Inspect all 256 archived held-out examples, compare base vs. GRPO outputs, and test expressions with the exact verifier (CPU only, no model download):

```bash
PYTHONPATH=src python3 -m countdown_grpo.demo
```

Open <http://127.0.0.1:8765>. To enable live generation with a trained LoRA adapter (or the [pilot W&B adapter artifact](https://wandb.ai/mohamedsobhi777/countdown-grpo/artifacts/model/uv3hjjih-adapter/v0)):

```bash
PYTHONPATH=src .venv/bin/python -m countdown_grpo.demo \
  --adapter outputs/countdown/adapter
```
