# Najdi Call-Agent Skill Adapters

This repo holds three single-skill LoRA adapters for [`AyoubChLin/Qwen3.5-9B-saudi-dialect`](https://huggingface.co/AyoubChLin/Qwen3.5-9B-saudi-dialect). Each adapter teaches a Najdi-dialect voice agent one behavior from phone calls. Each skill was trained alone, so its effect can be measured without the other skills' data mixed in.

| Skill | What it teaches | Train / test rows |
|---|---|---|
| [`end-call-reason`](end-call-reason/) | Detect why a caller wants to stop (busy, upset, reschedule, opt-out) and report it as `end_reason` | 600 / 150 |
| [`gender-addressing`](gender-addressing/) | Address the caller with the right grammatical gender, or stay neutral when there is no signal | 469 / 85 (see note) |
| [`customer-confused`](customer-confused/) | Re-explain in a different way when the caller didn't understand, instead of repeating | 400 / 200 |

**All data is synthetic.** It was generated, not collected from real calls. Each skill's README gives its evaluation results and their caveats. In short: only the end-call-reason result comes from a test set that is clearly separate from training.

## Getting the weights

Each `adapter_model.safetensors` is about 111 MB. That is over GitHub's 100 MB per-file limit, so the weights are attached to the [`v1.0` Release](../../releases/tag/v1.0) instead of being committed. To fetch all three:

```bash
python download_adapters.py
```

Each file lands in `<skill>/adapter/`, next to its `adapter_config.json`. That folder then loads with `PeftModel.from_pretrained(model, "<skill>/adapter")`.

## Demo

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Norah-Alsalhi/najdi-call-adapters/blob/main/demo/demo_colab.ipynb)

A Gradio app ([`demo/app.py`](demo/app.py)) loads the base model once and attaches all three adapters. You pick a skill, type what the caller says, and see the adapter's reply next to the base model's reply without an adapter.

The model needs an NVIDIA GPU. The easiest way to run it is the Colab notebook above, which prints a shareable link. On your own GPU machine:

```bash
pip install -r demo/requirements.txt
python download_adapters.py
python demo/app.py            # add --share for a public link, --no-4bit to load in 16-bit
```

Both ways need a `system_prompt.txt` in the repo root (see below). Expect each reply to take tens of seconds. The roughly 4.8K-token system prompt is processed on every request, and without the optional `flash-linear-attention` kernels Qwen3.5 runs a slower fallback path.

## Repo layout

```
demo/                 Gradio app + Colab notebook
<skill>/
  adapter/            adapter_config.json + chat_template.jinja (weights come from the Release)
  data/*.jsonl        training and test conversations (system prompt replaced by a placeholder)
  *.ipynb             training notebook (Google Colab), with its evaluation section
  README.md           usage, training details, evaluation and limitations
download_adapters.py  fetches the weights from the Release
fill_system_prompt.py fills the placeholder with your own system prompt
```

Each dataset row is a chat in `messages` format. The assistant turn is always one JSON object:

```json
{"reply": "...", "end_call": false, "state_update": {}}
```

The end-call-reason rows also include an `end_reason` field.

## The system prompt is not included

Every row was trained with the same long Najdi call-center system prompt (about 4.8K tokens). It covers dialect rules, tone, and the JSON output format. That prompt is not published. In this repo, each system message is the placeholder `<<SYSTEM_PROMPT>>`.

To train or evaluate, write your own prompt to `system_prompt.txt` and run:

```bash
python fill_system_prompt.py --prompt system_prompt.txt
```

This writes filled copies to `<skill>/data_filled/`, which is git-ignored. Use those files with the notebooks. The training notebooks ask you to upload the train and test files to Colab.

Note that the published adapters were trained with the original prompt. With a different prompt, their behavior, and the results of retraining, may differ.

## Training setup (all three)

| | |
|---|---|
| Method | QLoRA: base in 4-bit NF4, loss on assistant tokens only (`trl` `SFTTrainer`, `assistant_only_loss=True`) |
| LoRA | r=32, alpha=32, dropout=0, targets `q,k,v,o,gate,up,down_proj` |
| Optimizer | `adamw_8bit`, lr 5e-5, effective batch 16, max length 6144, seed 42 |
| Epochs | 3 (end-call-reason, customer-confused), 4 (gender-addressing) |

## Known gaps

- **gender-addressing:** The training file the notebook used (`gender_addressing_train.jsonl`, 469 rows) was not kept. `data/gender_addressing_sft.jsonl` (426 rows) is the closest available pool, and it **contains all 85 test rows**. Do not train on it and evaluate on `gender_addressing_test.jsonl` without removing those rows first. The notebook expects the file to be named `gender_addressing_train.jsonl`.
- **customer-confused:** The test set reuses the same 20 source explanations and 20 confusion phrases as the training set, so it does not measure generalization to new topics. `lora_customer_confused_test_result.ipynb` is the evaluation run behind the reported numbers. Its scoring is word overlap, which does not judge meaning.
- The data-generation and train/test split scripts mentioned in the notebooks are not included.
- None of the evaluations compare against the base model without an adapter.

## License

TBD. Confirm the base model's license first.
