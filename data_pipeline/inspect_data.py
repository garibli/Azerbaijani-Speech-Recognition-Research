#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
inspect_data.py

Look at random clips from the combined manifest so you can check data quality.

Examples:
  python data_pipeline/inspect_data.py --root E:/AZ_ASR_DATA
  python data_pipeline/inspect_data.py --root E:/AZ_ASR_DATA --flag bad_speech_rate --n 10
  python data_pipeline/inspect_data.py --root E:/AZ_ASR_DATA --flag bad_speech_rate --play
  python data_pipeline/inspect_data.py --root E:/AZ_ASR_DATA --split train --source yodas --play
"""

import argparse
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="AZ_ASR_DATA")
    ap.add_argument("--flag", help="only clips with this flag")
    ap.add_argument("--split", help="only clips in this split (train, rejected, dev ...)")
    ap.add_argument("--source", help="only clips from this source")
    ap.add_argument("--n", type=int, default=10, help="how many samples to show")
    ap.add_argument("--play", action="store_true", help="play each clip, press Enter for the next")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    root = Path(args.root).resolve()
    path = root / "manifests" / "all.jsonl"
    if not path.exists():
        sys.exit(f"Not found: {path}. Run the combine step first.")

    recs = [json.loads(line) for line in open(path, encoding="utf-8")]

    # Overview: flag counts per source
    if not (args.flag or args.split or args.source):
        table = Counter()
        for r in recs:
            for f in r["flags"]:
                table[(r["source"], f)] += 1
        print("Flag counts per source:\n")
        for (src, f), n in sorted(table.items()):
            print(f"  {src:<16} {f:<18} {n}")
        print("\nTip: add --flag NAME to see examples, and --play to listen.")
        return

    pick = [r for r in recs
            if (not args.flag or args.flag in r["flags"])
            and (not args.split or r["split"] == args.split)
            and (not args.source or r["source"] == args.source)]
    print(f"{len(pick)} matching clips, showing {min(args.n, len(pick))}\n")
    random.seed(args.seed)
    for r in random.sample(pick, min(args.n, len(pick))):
        audio = root / r["audio"]
        rate = len(r["text_norm"].replace(" ", "")) / r["duration"] if r["duration"] else 0
        print(f"[{r['source']} | {r['split']} | {r['duration']:.1f}s | {rate:.1f} chars/s]")
        print(f"  flags: {', '.join(r['flags']) or 'none'}")
        print(f"  text : {r['text']}")
        print(f"  file : {audio}")
        if args.play:
            if os.name == "nt":
                os.startfile(str(audio))
            else:
                print("  (auto play works on Windows only, open the file above)")
            input("  Press Enter for the next clip...")
        print()


if __name__ == "__main__":
    main()