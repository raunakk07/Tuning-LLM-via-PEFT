# Tuning-LLM-via-PEFT

Comparing parameter-efficient fine-tuning (PEFT) methods for adapting a pretrained `t5-small` to IMDB sentiment classification, all run on a free-tier Google Colab GPU.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/raunakk07/Tuning-LLM-via-PEFT/blob/main/PEFT_trials_extended-complete-run.ipynb)

## Overview

The notebook takes `t5-small` and fine-tunes it for binary sentiment classification five different ways, each freezing (almost) all of the base model and training only a small set of extra parameters:

1. **Prompt Tuning** — learns 10 soft virtual tokens, initialized from the text prompt `"Classify sentiment as positive or negative:"`
2. **Adapters (Pfeiffer)** — small bottleneck adapter modules inserted into each layer (reduction factor 16)
3. **LoRA — value projection only** — low-rank update (`r=8`, `alpha=32`) applied to the `v` attention projection
4. **LoRA — all attention projections** (`q`, `k`, `v`, `o`) — same rank/alpha/dropout as above, but ~4x the trainable parameters
5. **IA3** — learned per-channel rescaling vectors on `k`, `v`, and the feed-forward output projection `wo`

Dataset loading, tokenization, and the train/eval loop are defined **once** and reused by every method — each one just builds a PEFT-wrapped model and calls a shared `run_experiment(...)` helper, which logs trainable-parameter count, test accuracy, and training time into a shared `results` list. The final section turns that into a comparison table and bar charts.

## Task setup

- **Base model:** `t5-small` (seq2seq)
- **Dataset:** `stanfordnlp/imdb` — 20,000 train / 5,000 validation (held out from train) / 25,000 test
- **Framing:** classification is posed as text generation. Each review is wrapped as `"Classify sentiment: {review text}"`, and the model is trained to generate the target word `"positive"` or `"negative"`. At inference/eval time, the prediction is read directly off the logits for the two class tokens at the first decoder position (no free-form generation needed).
- **Hyperparameters:** max input length 256, batch size 8, 3 epochs, Adam optimizer with LR `1e-3`, seed 42

## Results

Actual results from a full run on a Colab T4 GPU:

| Method | Trainable Params | % of Model | Test Accuracy | Test Loss | Avg. Epoch Time |
|---|---:|---:|---:|---:|---:|
| LoRA (v only) | 147,456 | 0.243% | **90.02%** | 0.2446 | 244 s |
| IA3 | 43,008 | 0.071% | 88.74% | 0.2695 | 253 s |
| Adapters (Pfeiffer) | 399,744 | 0.656% | 88.58% | 0.2882 | 233 s |
| LoRA (q,k,v,o) | 589,824 | 0.965% | 83.64% | 0.3721 | 295 s |
| Prompt Tuning | 10,240 | 0.017% | 72.98% | 0.5896 | 258 s |

A few observations from these numbers:

- **LoRA (v only) is the best trade-off here** — highest accuracy while training under 0.25% of the model's parameters.
- **IA3 comes close to LoRA/Adapters with far fewer trainable parameters** (43K vs. 147K–590K), and trains slightly faster than the larger LoRA variant.
- **Widening LoRA to all attention projections hurts rather than helps** — 4x the trainable parameters of the `v`-only run but the lowest accuracy of the four "real" adapters, likely overfitting/optimization instability on a small trainable set with a relatively high LR.
- **Prompt Tuning trains the fewest parameters by a wide margin but lags well behind everything else**, suggesting 10 virtual tokens alone can't sufficiently steer `t5-small` for this task within 3 epochs.

The notebook also renders three bar charts (test accuracy, trainable % on a log scale, and average epoch time) side by side for a quick visual comparison.

## Running it

This notebook is designed to run top-to-bottom in **Google Colab** with a GPU runtime (developed/tested on a Tesla T4).

1. Open the notebook in Colab (badge above), or clone the repo and open `PEFT_trials_extended-complete-run.ipynb` locally / in Jupyter.
2. Make sure a GPU runtime is selected (`Runtime > Change runtime type > GPU`).
3. Run all cells in order. The first code cell installs dependencies:
   ```bash
   pip install -q datasets transformers peft adapters
   ```
   (a `torchao` uninstall step follows it, worked around a Colab-specific compatibility issue at the time this was run).
4. Each method's section trains for 3 epochs and appends a row to the shared `results` list; the **Comparison** section near the end builds the results table and charts once all methods have been run.

A full run of all five methods takes roughly 65–70 minutes total on a T4.

### Saving checkpoints

Each method section has a commented-out `save_and_download(...)` call that, if uncommented, zips the trained model/adapter and downloads it via `google.colab.files` — useful if you want to keep a specific checkpoint rather than just the summary metrics.

## Repo contents

| File | Description |
|---|---|
| `PEFT_trials_extended-complete-run.ipynb` | The full notebook: shared setup, all five PEFT method runs, and the final comparison/plots |

## Notes

- Only `v` was targeted in the smaller LoRA config and `q,k,v,o` in the larger one — both are standard T5 attention projection names, not the full set of linear layers in the block.
- Results will vary run-to-run and across GPU types; treat the table above as one data point rather than a definitive ranking of these methods in general.
