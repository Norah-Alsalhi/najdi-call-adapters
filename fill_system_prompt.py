"""Fill the <<SYSTEM_PROMPT>> placeholder in every dataset with your own system prompt.

The original system prompt is not published, so each row's system message is a
placeholder. Run this before training or evaluating:

    python fill_system_prompt.py --prompt system_prompt.txt

For each skill, it writes <skill>/data_filled/*.jsonl and leaves <skill>/data/ untouched.
"""
import argparse
import json
from pathlib import Path

PLACEHOLDER = "<<SYSTEM_PROMPT>>"
ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompt", required=True, type=Path, help="text file containing your system prompt")
    args = ap.parse_args()
    prompt = args.prompt.read_text(encoding="utf-8").strip()
    if not prompt:
        raise SystemExit(f"{args.prompt} is empty")

    for src in sorted(ROOT.glob("*/data/*.jsonl")):
        dst_dir = src.parent.parent / "data_filled"
        dst_dir.mkdir(exist_ok=True)
        dst = dst_dir / src.name
        n = 0
        with src.open(encoding="utf-8") as f, dst.open("w", encoding="utf-8", newline="\n") as g:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                for m in row["messages"]:
                    if m["role"] == "system" and m["content"] == PLACEHOLDER:
                        m["content"] = prompt
                g.write(json.dumps(row, ensure_ascii=False) + "\n")
                n += 1
        print(f"{dst.relative_to(ROOT)}: {n} rows")


if __name__ == "__main__":
    main()
