# Najdi Call Agent: Customer Confused / Re-explanation (LoRA)

A LoRA adapter for [`AyoubChLin/Qwen3.5-9B-saudi-dialect`](https://huggingface.co/AyoubChLin/Qwen3.5-9B-saudi-dialect) for the moment a caller says they did not understand. The agent should explain the same point again in a different way, not repeat itself word for word. The training data uses five strategies:
- Simplify
- Give a concrete example
- Go step by step
- Define the term
- Use an analogy

It is one of three single-skill adapters trained the same way:
- [End-call reason](../end-call-reason/)
- [Gender addressing](../gender-addressing/)
- Customer confused (this one)

> **The training and test data are fully synthetic.** The evaluation below is weak; see "Evaluation".

## What it does

Input: the agent's previous explanation, followed by a confused caller turn.

```
user:      الباقة أدفع شهري ولا مرة وحدة؟
assistant: {"reply": "الباقة رسومها سنوية، تُدفع مرة وحدة وتغطي السنة كاملة.", "end_call": false, "state_update": {}}
user:      وش تقول ما فهمتك؟
```

Expected output:

```json
{"reply": "أكيد، خلها مثل اشتراك النادي السنوي: دفعة بالبداية مرة، ودخول طول السنة.", "end_call": false, "state_update": {}}
```

## Usage

```python
import json, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

BASE = "AyoubChLin/Qwen3.5-9B-saudi-dialect"
ADAPTER = "customer-confused/adapter"  # run download_adapters.py first (from the repo root)

tokenizer = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(
    BASE,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True),
    device_map="auto",
)
model = PeftModel.from_pretrained(model, ADAPTER).eval()

prior = {"reply": "الباقة رسومها سنوية، تُدفع مرة وحدة وتغطي السنة كاملة.",
         "end_call": False, "state_update": {}}
messages = [
    {"role": "system", "content": SYSTEM_PROMPT},  # see "System prompt" below
    {"role": "user", "content": "الباقة أدفع شهري ولا مرة وحدة؟"},
    {"role": "assistant", "content": json.dumps(prior, ensure_ascii=False)},
    {"role": "user", "content": "وش تقول ما فهمتك؟"},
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
| Training rows | 400 two-turn conversations (synthetic): 20 source explanations x 20 confusion phrases |
| Method | QLoRA: base in 4-bit NF4 (double quant, bf16 compute), loss on assistant tokens only |
| LoRA | r=32, alpha=32, dropout=0, targets `q,k,v,o,gate,up,down_proj` (58.2M trainable params, 0.65%) |
| Optimizer | `adamw_8bit`, lr 5e-5, batch 4 x grad accum 4 (effective 16) |
| Schedule | 3 epochs, 75 steps, max length 6144, seed 42 |
| Final logged train loss | 0.263 (mean token accuracy 0.938); still falling at the end of training |
| Libraries | `transformers`, `peft`, `trl` 1.12.0, `bitsandbytes` |

No validation set was used during training.

`adapter/chat_template.jinja` is the training variant of the base model's template, with `{% generation %}` markers for assistant-only loss. It is included so training can be reproduced. Inference does not need it.

## Evaluation

The test set has 200 synthetic rows, decoded greedily. Each reply was scored with a word-overlap heuristic: Jaccard similarity over Arabic content words, with stop words removed.
- **parrot**: overlap with the original explanation of 0.60 or more.
- **off-topic**: overlap below 0.12 with both the original explanation and the gold reply.
- **re-explained**: anything else.

| Outcome | Count |
|---|---|
| Re-explained | 121 / 200 (60.5%) |
| Parroted | 0 / 200 |
| Off-topic | 79 / 200 (39.5%) |

**This evaluation is weak:**
- **The test set is not held out.** It reuses the same 20 source explanations and the same 20 confusion phrases as the training set. 166 of the 200 test contexts are identical to a training context, so the result says nothing about new topics.
- **The heuristic does not judge meaning.** Reading the flagged samples by hand turned up correct re-explanations marked off-topic only because they share few words with the reference. Other replies were factually wrong or contradicted the original explanation, and word overlap cannot catch that.
- **No baseline.** The base model was not run without the adapter on the same test.

## Limitations

- Najdi Saudi Arabic only.
- It was trained on only 20 explanation topics. Expect weaker behavior on topics outside them.
- Re-explanations can drift from the facts in the original explanation. Do not use it where accuracy matters without a factual check.
- It is not ready for production without evaluation on real call transcripts.
