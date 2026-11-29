"""Gradio demo: try each skill adapter next to the base model without an adapter.

Run from the repo root on a machine with an NVIDIA GPU (or use demo/demo_colab.ipynb):

    python download_adapters.py
    python demo/app.py --share

The system prompt is read from system_prompt.txt in the repo root (see the README).
"""
import argparse
import json
import os
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE_MODEL = os.environ.get("BASE_MODEL", "AyoubChLin/Qwen3.5-9B-saudi-dialect")
MAX_NEW_TOKENS = 200
SKILLS = ["end-call-reason", "gender-addressing", "customer-confused"]


# ---------------------------------------------------------------------------
# Prompt building - mirrors the training data format exactly.
# ---------------------------------------------------------------------------

def end_reason_messages(system_prompt, utterance):
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": utterance.strip()},
    ]


def gender_messages(system_prompt, utterance, name):
    name = (name or "").strip()
    if name:
        state = f"collected: name={name}\nmissing: (none)\ncurrent step: (complete)"
    else:
        state = "collected: (none)\nmissing: name\ncurrent step: name"
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"{utterance.strip()}\n\n{state}"},
    ]


def confused_messages(system_prompt, question, explanation, confusion):
    prior = {"reply": explanation.strip(), "end_call": False, "state_update": {}}
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question.strip()},
        {"role": "assistant", "content": json.dumps(prior, ensure_ascii=False)},
        {"role": "user", "content": confusion.strip()},
    ]


def parse_reply(raw):
    """Return (spoken reply, parsed JSON or an error dict)."""
    text = raw.split("</think>")[-1].strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return str(obj.get("reply", "")), obj
    except ValueError:
        pass
    return text, {"error": "model output is not a JSON object", "raw": raw}


# ---------------------------------------------------------------------------
# Model: one base model, three adapters attached, switched per request.
# ---------------------------------------------------------------------------

class Engine:
    def __init__(self, load_in_4bit=True):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        missing = [s for s in SKILLS if not (ROOT / s / "adapter" / "adapter_model.safetensors").exists()]
        if missing:
            raise SystemExit(f"Missing adapter weights for {missing}. Run: python download_adapters.py")
        if not torch.cuda.is_available():
            raise SystemExit("No CUDA GPU found. This 9B model needs an NVIDIA GPU (e.g. Google Colab).")

        self.torch = torch
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        kwargs = {"device_map": "auto", "dtype": dtype}
        if load_in_4bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_use_double_quant=True,
            )
        print(f"Loading {BASE_MODEL} ({'4-bit' if load_in_4bit else dtype}) ...")
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
        base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, **kwargs)

        first, *rest = SKILLS
        self.model = PeftModel.from_pretrained(base, str(ROOT / first / "adapter"), adapter_name=first)
        for skill in rest:
            self.model.load_adapter(str(ROOT / skill / "adapter"), adapter_name=skill)
        self.model.eval()
        self.lock = threading.Lock()  # set_adapter is global state: one request at a time
        print("Model and adapters loaded:", SKILLS)

    def generate(self, messages, adapter):
        """Greedy decoding, same as the evaluation notebooks. adapter=None means base model."""
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.tokenizer(text=prompt, return_tensors="pt").to(self.model.device)
        gen = dict(max_new_tokens=MAX_NEW_TOKENS, do_sample=False, pad_token_id=self.tokenizer.eos_token_id)
        with self.lock, self.torch.no_grad():
            start = time.time()
            if adapter is None:
                with self.model.disable_adapter():
                    out = self.model.generate(**enc, **gen)
            else:
                self.model.set_adapter(adapter)
                out = self.model.generate(**enc, **gen)
            seconds = time.time() - start
        raw = self.tokenizer.decode(out[0][enc.input_ids.shape[-1]:], skip_special_tokens=True)
        return raw, seconds


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

EXAMPLES = {
    # Taken from the synthetic test sets.
    "end-call-reason": [
        ["معذرة، بس عندي موعد طبيب الحين"],
        ["سيت من كثر الاتصالات"],
        ["وش رايك تتصل بعد بكرة بدال كذا؟"],
        ["توقفوا عن الاتصال فيني بتاتًا"],
        ["طيب، الموعد مضبوط، شكرًا"],
    ],
    "gender-addressing": [
        ["ممكن أغير موعد التوصيل؟", "جواهر العتيبي"],
        ["هل أقدر أكمل التسجيل بعدين؟", "خالد السبيعي"],
        ["أنا مستعدة أرسل كل الأوراق المطلوبة الحين", ""],
        ["أنا متأكد إن المشكلة بكرت الغسالة مو بالموتور", ""],
        ["كم سعر الليلة شامل الفطور؟", ""],
    ],
    "customer-confused": [
        ["ليش ما ينفع أدخل الغرفة قبل الظهر؟",
         "موعد الدخول الساعة ثلاث عصرًا لأن الغرفة تحتاج وقت تنظيف وتجهيز بعد الضيف السابق.",
         "ما فهمت الفكرة، ممكن أكثر؟"],
        ["وش يعني قراءة تقديرية للعداد؟",
         "القراءة التقديرية فاتورة محسوبة على متوسط الاستهلاك السابق لما تتعذّر القراءة الفعلية.",
         "ممكن توضح أكثر؟"],
        ["وش هو مبلغ الضمان اللي بيتحجز؟",
         "مبلغ الضمان مبلغ يُحجَز مؤقتًا على البطاقة عند الاستلام، ويُرجَّع بعد إرجاع السيارة سليمة.",
         "صراحة ما استوعبت"],
    ],
}

INTRO = """
# Najdi Call-Agent Skill Adapters

Three LoRA adapters on `AyoubChLin/Qwen3.5-9B-saudi-dialect`, each trained on one call-center skill.
Pick a skill, enter a caller turn, and compare the adapter's reply with the base model's reply.

All training data is synthetic. Expect each reply to take tens of seconds, because the system prompt is about 4.8K tokens.
"""


def build_ui(engine, system_prompt):
    import gradio as gr

    def run(skill, messages, compare):
        a_raw, a_sec = engine.generate(messages, adapter=skill)
        a_reply, a_json = parse_reply(a_raw)
        if compare:
            b_raw, b_sec = engine.generate(messages, adapter=None)
            b_reply, b_json = parse_reply(b_raw)
            timing = f"Adapter: {a_sec:.1f}s | Base: {b_sec:.1f}s"
        else:
            b_reply, b_json = "", None
            timing = f"Adapter: {a_sec:.1f}s"
        return a_reply, a_json, b_reply, b_json, timing

    def outputs_block():
        with gr.Row():
            with gr.Column():
                gr.Markdown("### With adapter")
                a_reply = gr.Textbox(label="Spoken reply", rtl=True, interactive=False)
                a_json = gr.JSON(label="Full JSON output")
            with gr.Column():
                gr.Markdown("### Base model (no adapter)")
                b_reply = gr.Textbox(label="Spoken reply", rtl=True, interactive=False)
                b_json = gr.JSON(label="Full JSON output")
        timing = gr.Markdown()
        return [a_reply, a_json, b_reply, b_json, timing]

    with gr.Blocks(title="Najdi Call-Agent Adapters") as demo:
        gr.Markdown(INTRO)
        compare = gr.Checkbox(value=True, label="Also run the base model for comparison (doubles the wait)")

        with gr.Tab("End-call reason"):
            gr.Markdown("Detects whether the caller wants to stop, and why: `end_reason` in the JSON.")
            utt = gr.Textbox(label="Caller says", rtl=True)
            btn = gr.Button("Run", variant="primary")
            gr.Examples(EXAMPLES["end-call-reason"], inputs=[utt])
            outs = outputs_block()
            btn.click(lambda u, c: run("end-call-reason", end_reason_messages(system_prompt, u), c),
                      inputs=[utt, compare], outputs=outs)

        with gr.Tab("Gender addressing"):
            gr.Markdown("Addresses the caller with the right grammatical gender, or stays neutral when there is no signal.")
            g_utt = gr.Textbox(label="Caller says", rtl=True)
            g_name = gr.Textbox(label="Caller's name from the call state (leave empty if unknown)", rtl=True)
            g_btn = gr.Button("Run", variant="primary")
            gr.Examples(EXAMPLES["gender-addressing"], inputs=[g_utt, g_name])
            g_outs = outputs_block()
            g_btn.click(lambda u, n, c: run("gender-addressing", gender_messages(system_prompt, u, n), c),
                        inputs=[g_utt, g_name, compare], outputs=g_outs)

        with gr.Tab("Customer confused"):
            gr.Markdown("When the caller didn't understand, re-explains in a different way instead of repeating.")
            c_q = gr.Textbox(label="Caller's question", rtl=True)
            c_exp = gr.Textbox(label="Agent's previous explanation", rtl=True)
            c_conf = gr.Textbox(label="Caller says they didn't understand", rtl=True)
            c_btn = gr.Button("Run", variant="primary")
            gr.Examples(EXAMPLES["customer-confused"], inputs=[c_q, c_exp, c_conf])
            c_outs = outputs_block()
            c_btn.click(lambda q, e, f, c: run("customer-confused", confused_messages(system_prompt, q, e, f), c),
                        inputs=[c_q, c_exp, c_conf, compare], outputs=c_outs)

    return demo


def main():
    ap = argparse.ArgumentParser(description="Gradio demo for the Najdi call-agent adapters")
    ap.add_argument("--system-prompt", type=Path, default=ROOT / "system_prompt.txt")
    ap.add_argument("--no-4bit", action="store_true", help="load the base model in 16-bit (needs ~20 GB of GPU memory)")
    ap.add_argument("--share", action="store_true", help="create a public Gradio link (needed on Colab)")
    args = ap.parse_args()

    if not args.system_prompt.exists():
        raise SystemExit(f"System prompt not found: {args.system_prompt}. See the README.")
    system_prompt = args.system_prompt.read_text(encoding="utf-8").strip()

    engine = Engine(load_in_4bit=not args.no_4bit)
    build_ui(engine, system_prompt).queue().launch(share=args.share)


if __name__ == "__main__":
    main()
