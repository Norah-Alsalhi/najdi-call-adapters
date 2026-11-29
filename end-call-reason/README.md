# Najdi Call Agent: End-Call Reason (LoRA)

A LoRA adapter for [`AyoubChLin/Qwen3.5-9B-saudi-dialect`](https://huggingface.co/AyoubChLin/Qwen3.5-9B-saudi-dialect) that teaches a Najdi-dialect voice agent to recognize why a caller wants to stop. The agent then returns that reason as a field in its JSON reply.

It is one of three single-skill adapters trained the same way:
- End-call reason (this one)
- [Gender addressing](../gender-addressing/)
- [Customer confused (re-explanation)](../customer-confused/)

> **The training and test data are fully synthetic.** All reported numbers come from synthetic test sets produced by the same generator as the training data. Real-call performance has not been measured.

## What it does

Given a caller's utterance, the model replies with one JSON object:

```json
{"reply": "ما يصير إزعاج، بنعاود الاتصال لاحقًا.", "end_call": false, "end_reason": "caller_busy", "state_update": {}}
```

| `end_reason` | Meaning |
|---|---|
| `""` | No end signal: the conversation continues normally |
| `caller_busy` | Caller says it is not a good time |
| `caller_upset` | Caller is annoyed or upset |
| `reschedule` | Caller asks to be called back at another time |
| `opt_out` | Caller asks not to be contacted again |

## Usage

```python
import json, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

BASE = "AyoubChLin/Qwen3.5-9B-saudi-dialect"
ADAPTER = "end-call-reason/adapter"  # run download_adapters.py first (from the repo root)

tokenizer = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(
    BASE,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True),
    device_map="auto",
)
model = PeftModel.from_pretrained(model, ADAPTER).eval()

messages = [
    {"role": "system", "content": SYSTEM_PROMPT},  # see "System prompt" below
    {"role": "user", "content": "مو وقتي هالوقت، آسف"},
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
| Training rows | 600 single-turn conversations (synthetic) |
| Label distribution | `caller_busy` 120, `caller_upset` 120, `reschedule` 120, `opt_out` 120, none 120 |
| Method | QLoRA: base in 4-bit NF4 (double quant, bf16 compute), loss on assistant tokens only |
| LoRA | r=32, alpha=32, dropout=0, targets `q,k,v,o,gate,up,down_proj` (58.2M trainable params, 0.65%) |
| Optimizer | `adamw_8bit`, lr 5e-5, batch 4 x grad accum 4 (effective 16) |
| Schedule | 3 epochs, 114 steps, max length 6144, seed 42 |
| Final logged train loss | 0.052 (mean token accuracy 0.979) |
| Libraries | `transformers`, `peft`, `trl` 1.12.0, `bitsandbytes` |

No validation set was used during training.

`adapter/chat_template.jinja` is the training variant of the base model's template, with `{% generation %}` markers for assistant-only loss. It is included so training can be reproduced. Inference does not need it.

## Evaluation

The test set has 150 synthetic rows. None of its caller utterances appear in the training data. The model was decoded greedily, and its `end_reason` was compared with the expected label by exact match.

| `end_reason` | Precision | Recall |
|---|---|---|
| none | 100% | 100% |
| `caller_busy` | 100% | 100% |
| `caller_upset` | 100% | 100% |
| `opt_out` | 100% | 100% |
| `reschedule` | 100% | 100% |

**Read these numbers with care:**
- The test utterances come from the same generator as the training data. This shows the adapter fits that distribution, not that it handles real callers.
- Only `end_reason` was scored. The `end_call` flag was not evaluated.
- The 600 training targets contain only **30 distinct reply sentences**, so the adapter answers with stock phrases.
- The base model was not run without the adapter on the same test, so the improvement over the base model is not measured.

## Limitations

- Najdi Saudi Arabic only. It assumes short spoken-style utterances.
- Each turn is classified on its own, with no wider conversation history.
- It is not ready for production without evaluation on real call transcripts.
