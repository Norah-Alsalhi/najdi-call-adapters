# Najdi Call Agent: Gender Addressing (LoRA)

A LoRA adapter for [`AyoubChLin/Qwen3.5-9B-saudi-dialect`](https://huggingface.co/AyoubChLin/Qwen3.5-9B-saudi-dialect) that teaches a Najdi-dialect voice agent to address the caller with the right grammatical gender, for example `تقدر`/`تقدرين` or `جاهز`/`جاهزة`. When there is no signal, it falls back to a neutral form.

It is one of three single-skill adapters trained the same way:
- [End-call reason](../end-call-reason/)
- Gender addressing (this one)
- [Customer confused (re-explanation)](../customer-confused/)

> **The training and test data are fully synthetic.** The evaluation below has a known problem; see "Evaluation".

## What it does

The training data covers three situations:

| Category | Signal | Intended behavior |
|---|---|---|
| `name_based` | The caller's name is in the call state | Use the gender form that matches the name |
| `self_reference` | The caller refers to themselves with a gendered form | Mirror that form |
| `unknown_neutral` | No signal | Use a gender-neutral phrasing |

The user turn carries the call state as plain text under the utterance:

```
أبي أثبت الموعد الحين

collected: name=سارة العتيبي
missing: (none)
current step: (complete)
```

Expected output:

```json
{"reply": "تمام، تقدرين تثبتينه الحين، أي وقت يناسبك؟", "end_call": false, "state_update": {}}
```

## Usage

```python
import json, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

BASE = "AyoubChLin/Qwen3.5-9B-saudi-dialect"
ADAPTER = "gender-addressing/adapter"  # run download_adapters.py first (from the repo root)

tokenizer = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(
    BASE,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True),
    device_map="auto",
)
model = PeftModel.from_pretrained(model, ADAPTER).eval()

user_turn = ("أبي أثبت الموعد الحين\n\n"
             "collected: name=سارة العتيبي\nmissing: (none)\ncurrent step: (complete)")
messages = [
    {"role": "system", "content": SYSTEM_PROMPT},  # see "System prompt" below
    {"role": "user", "content": user_turn},
]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text=prompt, return_tensors="pt").to(model.device)
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=256, do_sample=False,
                         pad_token_id=tokenizer.eos_token_id)
raw = tokenizer.decode(out[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True)
print(json.loads(raw))
```

Thinking mode is off by default in the base model's chat template, which matches training. Do not pass `enable_thinking=True`.

### System prompt

Every training row used the same fixed Najdi call-center system prompt (about 4.8K tokens). It covers dialect rules, tone, and the JSON output format. **That prompt is not included in this repository.** See the [main README](../README.md#the-system-prompt-is-not-included) for how to supply your own. The adapter has only been trained and tested with it in context. Behavior with a different system prompt has not been measured.

## Training

| | |
|---|---|
| Training rows | 469 single-turn conversations (synthetic) |
| Method | QLoRA: base in 4-bit NF4 (double quant, bf16 compute), loss on assistant tokens only |
| LoRA | r=32, alpha=32, dropout=0, targets `q,k,v,o,gate,up,down_proj` (58.2M trainable params, 0.65%) |
| Optimizer | `adamw_8bit`, lr 5e-5, batch 4 x grad accum 4 (effective 16) |
| Schedule | 4 epochs, 120 steps, max length 6144, seed 42 |
| Final logged train loss | 0.187 (mean token accuracy 0.954) |
| Libraries | `transformers`, `peft`, `trl` 1.12.0, `bitsandbytes` |

No validation set was used during training.

`adapter/chat_template.jinja` is the training variant of the base model's template, with `{% generation %}` markers for assistant-only loss. It is included so training can be reproduced. Inference does not need it.

## Evaluation

The test set has 85 synthetic rows. Each reply was scored by a rule-based classifier built on 66 masculine/feminine Najdi word-form pairs, and got one of four outcomes:

| Outcome | Meaning |
|---|---|
| match | Expected gender used |
| dodge | Neutral form where a gendered one was expected; safe, but not what was asked |
| wrong | The other gender was used |
| leak | Gendered form where neutral was expected |

The saved notebook log shows 83 of the 85 outcomes:

| Category | match | dodge | wrong |
|---|---|---|---|
| `name_based` | 27 | 3 | 2 |
| `self_reference` | 27 | 0 | 0 |
| `unknown_neutral` | 24 | 0 | 0 |
| **Total** | **78** | **3** | **2** |

**This result is unverified.** All 85 test rows also appear verbatim in `gender_addressing_sft.jsonl`, the dataset file kept with this project. The file actually used for training (469 rows) was not kept. So there is no way to confirm the test rows were held out, and the number may reflect memorization. The base model was also not run without the adapter on the same test.

## Limitations and risks

- In `name_based` rows, the adapter infers grammatical gender from the caller's name. A name does not reliably show how someone wants to be addressed. Both errors in the log were in this category. Decide whether name-based inference suits your deployment, and consider making the neutral form the default.
- Najdi Saudi Arabic only.
- It is not ready for production without evaluation on real call transcripts.
