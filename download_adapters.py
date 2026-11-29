"""Download the adapter weights from this repo's GitHub Release.

The weight files (about 111 MB each) are over GitHub's 100 MB per-file limit for
normal commits, so they are attached to a Release instead. This script puts each one
at <skill>/adapter/adapter_model.safetensors, next to its adapter_config.json:

    python download_adapters.py
    python download_adapters.py --skills end-call-reason --tag v1.0
"""
import argparse
import urllib.request
from pathlib import Path

REPO = "Norah-Alsalhi/najdi-call-adapters"
SKILLS = ["end-call-reason", "gender-addressing", "customer-confused"]
ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=REPO, help="GitHub repo as OWNER/NAME")
    ap.add_argument("--tag", default="v1.0", help="release tag")
    ap.add_argument("--skills", nargs="+", default=SKILLS, choices=SKILLS)
    args = ap.parse_args()

    for skill in args.skills:
        dst = ROOT / skill / "adapter" / "adapter_model.safetensors"
        if dst.exists():
            print(f"{dst.relative_to(ROOT)}: already present, skipping")
            continue
        url = f"https://github.com/{args.repo}/releases/download/{args.tag}/{skill}.safetensors"
        print(f"downloading {url}")
        tmp = dst.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(dst)
        print(f"  -> {dst.relative_to(ROOT)} ({dst.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
