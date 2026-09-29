#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
align_clean.py

Checks every training clip by lining up the text with the audio, word by word.

Why: many clips in the public datasets were cut in the middle of a sentence,
but their text still holds the words that got cut off. Training on those
teaches the model to invent words. This tool finds them.

For each clip it does three things:
  1. gives every word a score, meaning how well it matches the sound
  2. trims words at the start or end that have no sound behind them
  3. drops the clip if the text and the audio really don't match

Examples (start small, then run everything):
  python data_pipeline/align_clean.py --root E:/AZ_ASR_DATA --sample 200
  python data_pipeline/align_clean.py --root E:/AZ_ASR_DATA --source worldspeech
  python data_pipeline/align_clean.py --root E:/AZ_ASR_DATA
  python data_pipeline/align_clean.py --root E:/AZ_ASR_DATA --rebuild-only
"""

import argparse
import json
import math
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

MODEL_ID = "facebook/mms-1b-all"
TARGET_LANG = "azj-script_latin"
FRAME_SECONDS = 0.02  # wav2vec2 gives one frame per 20 ms
FOLD = str.maketrans({"ə": "e", "ğ": "g", "ı": "i", "ö": "o", "ş": "s", "ü": "u", "ç": "c"})
SCHWA_FIX = str.maketrans({"\u04d9": "ə", "\u04d8": "Ə", "\u01dd": "ə", "\u018e": "Ə"})


def log(m):
    print(m, flush=True)


def az_lower(s):
    return s.replace("I", "ı").replace("İ", "i").lower()


ONES = ["", "bir", "iki", "üç", "dörd", "beş", "altı", "yeddi", "səkkiz", "doqquz"]
TENS = ["", "on", "iyirmi", "otuz", "qırx", "əlli", "altmış", "yetmiş", "səksən", "doxsan"]
SCALES = [(10 ** 12, "trilyon"), (10 ** 9, "milyard"), (10 ** 6, "milyon"), (1000, "min")]


def number_to_az(n):
    if n == 0:
        return "sıfır"
    parts = []
    for value, name in SCALES:
        if n >= value:
            count, n = n // value, n % value
            if not (value == 1000 and count == 1):
                parts.append(number_to_az(count))
            parts.append(name)
    if n >= 100:
        hundreds, n = n // 100, n % 100
        if hundreds > 1:
            parts.append(ONES[hundreds])
        parts.append("yüz")
    if n >= 10:
        parts.append(TENS[n // 10])
        n %= 10
    if n > 0:
        parts.append(ONES[n])
    return " ".join(p for p in parts if p)


def expand_numbers(text):
    def repl(m):
        digits = m.group(0).replace(".", "").replace(",", "")
        if not digits.isdigit() or len(digits) > 15:
            return " "
        return " " + number_to_az(int(digits)) + " "
    return re.sub(r"\d[\d.,]*", repl, text)


def prepare_words(text):
    """Keeps the original words as written, plus a clean version for the model."""
    original = (text or "").split()
    groups = []
    for w in original:
        c = unicodedata.normalize("NFC", w).translate(SCHWA_FIX).replace("\u0307", "")
        c = expand_numbers(az_lower(c))
        c = "".join(" " if unicodedata.category(ch)[0] in "PS" else ch for ch in c)
        groups.append([p for p in c.split() if p])
    return original, groups


def clean_for_align(text):
    s = unicodedata.normalize("NFC", text or "").translate(SCHWA_FIX).replace("\u0307", "")
    s = az_lower(s)
    s = "".join(" " if unicodedata.category(c)[0] in "PSN" else c for c in s)
    return re.sub(r"\s+", " ", s).strip()


def to_vocab(word, vocab):
    """Turns a word into model symbols, dropping anything the model can't write."""
    out = []
    for ch in word:
        if ch in vocab:
            out.append(ch)
            continue
        folded = ch.translate(FOLD)
        if folded in vocab:
            out.append(folded)
    return out


# ---------------------------------------------------------------------------
# Forced alignment: find the best path through the audio for this exact text
# ---------------------------------------------------------------------------
def forced_align(logp, tokens, blank=0):
    """
    logp: frames x symbols, log probabilities
    tokens: the text as symbol ids
    Returns the frame where each token sits, or None if the text cannot fit.
    """
    import numpy as np

    T = logp.shape[0]
    ext = [blank]
    for t in tokens:
        ext.extend([t, blank])
    S = len(ext)
    if T < len(tokens):
        return None

    NEG = -1e30
    prev = np.full(S, NEG, dtype=np.float32)
    prev[0] = logp[0, ext[0]]
    if S > 1:
        prev[1] = logp[0, ext[1]]
    back = np.zeros((T, S), dtype=np.int8)

    ext_arr = np.asarray(ext)
    can_skip = np.zeros(S, dtype=bool)
    for s in range(2, S):
        can_skip[s] = ext[s] != blank and ext[s] != ext[s - 2]

    for t in range(1, T):
        stay = prev
        step = np.full(S, NEG, dtype=np.float32)
        step[1:] = prev[:-1]
        skip = np.full(S, NEG, dtype=np.float32)
        skip[2:] = np.where(can_skip[2:], prev[:-2], NEG)
        best = np.maximum(np.maximum(stay, step), skip)
        choice = np.where(best == stay, 0, np.where(best == step, 1, 2)).astype(np.int8)
        back[t] = choice
        prev = best + logp[t, ext_arr]

    s = int(S - 1 if prev[S - 1] >= prev[S - 2] else S - 2)
    path = np.zeros(T, dtype=np.int32)
    for t in range(T - 1, -1, -1):
        path[t] = s
        s = int(s) - int(back[t, s])
    scores = logp[np.arange(T), ext_arr[path]]
    return ext_arr, path, scores


def word_timings(words, vocab_ids, logp, blank=0):
    """Aligns the whole text, then reports a time span and a score per word."""
    import numpy as np

    tokens, owner = [], []
    for wi, ids in enumerate(vocab_ids):
        if not ids:
            continue
        for tid in ids:
            tokens.append(tid)
            owner.append(wi)
    if not tokens:
        return None
    out = forced_align(logp, tokens, blank)
    if out is None:
        return None
    ext_arr, path, scores = out

    spans = defaultdict(list)
    for t, s in enumerate(path):
        if s % 2 == 1:  # odd positions are real symbols, even ones are blanks
            spans[owner[(s - 1) // 2]].append((t, float(scores[t])))
    result = []
    for wi, w in enumerate(words):
        frames = spans.get(wi)
        if not frames:
            result.append(dict(word=w, start=None, end=None, prob=0.0, frames=0))
            continue
        ts = [f[0] for f in frames]
        mean_lp = sum(f[1] for f in frames) / len(frames)
        result.append(dict(word=w, start=ts[0] * FRAME_SECONDS,
                           end=(ts[-1] + 1) * FRAME_SECONDS,
                           prob=float(math.exp(mean_lp)), frames=len(ts)))
    return result


# ---------------------------------------------------------------------------
# Deciding what to trim and what to drop
# ---------------------------------------------------------------------------
def uncovered_symbols(merged, logp, blank):
    """
    Looks for a word that is missing from the text.

    The model fires a short spike for each sound it hears. Forced alignment
    ties most spikes to a word. A few strays are normal, roughly one per word
    boundary. A word missing from the text is different: it leaves one CLUSTER
    of strays sitting together in the same place. So this returns the size of
    the biggest cluster, not the total number of strays.

    Only the stretch between the first and last kept word is checked, so words
    trimmed at the edges are not counted.
    """
    import numpy as np

    spans = [(m["start"], m["end"]) for m in merged if m["start"] is not None]
    if not spans:
        return 0
    first = int(min(a for a, _ in spans) / FRAME_SECONDS)
    last = min(len(logp), int(max(b for _, b in spans) / FRAME_SECONDS) + 1)

    covered = np.zeros(len(logp), dtype=bool)
    for a, b in spans:
        covered[int(a / FRAME_SECONDS):min(len(logp), int(b / FRAME_SECONDS) + 1)] = True
    spikes = np.argmax(logp, axis=-1) != blank

    biggest = run = 0
    for t in range(first, last):
        if covered[t]:
            run = 0
        elif spikes[t]:
            run += 1
            biggest = max(biggest, run)
    return int(biggest)


def merge_by_original(timings, owner, original):
    """Puts the scores of split pieces (like '25' -> 'iyirmi beş') back together."""
    merged = [dict(word=w, start=None, end=None, prob=0.0, frames=0) for w in original]
    for t, gi in zip(timings, owner):
        m = merged[gi]
        if t["frames"] == 0:
            continue
        total = m["frames"] + t["frames"]
        m["prob"] = (m["prob"] * m["frames"] + t["prob"] * t["frames"]) / total
        m["frames"] = total
        m["start"] = t["start"] if m["start"] is None else min(m["start"], t["start"])
        m["end"] = t["end"] if m["end"] is None else max(m["end"], t["end"])
    return merged


def letter_count(word):
    return sum(1 for ch in word if ch.isalpha())


def trim_edges(stats, original, duration, args):
    """
    Removes words at the start or end that the audio does not contain.

    Datasets are often cut mid sentence while the text keeps the whole
    sentence, so the last word or two have no sound behind them. This only
    removes a word when its match is very weak AND it sits at the very edge
    of the clip, and it never removes more than --max-trim-words per edge.
    """
    n = len(stats)
    keep_a, keep_b = 0, n

    def absent(i):
        prob, frames, _, _ = stats[i]
        if frames == 0:
            return True
        if prob >= args.trim_prob:
            return False
        # a word that is really spoken gets several frames per letter; one that
        # is missing gets squashed into the minimum the aligner can give it
        room = max(2.0, letter_count(original[i]) * args.min_frames_per_letter)
        return frames <= room

    cut = 0
    while keep_b - keep_a > 1 and cut < args.max_trim_words:
        _, _, _, end = stats[keep_b - 1]
        at_edge = end < 0 or end > duration - args.edge_seconds
        if absent(keep_b - 1) and at_edge:
            keep_b -= 1
            cut += 1
        else:
            break

    cut = 0
    while keep_b - keep_a > 1 and cut < args.max_trim_words:
        _, _, start, _ = stats[keep_a]
        at_edge = start < 0 or start < args.edge_seconds
        if absent(keep_a) and at_edge:
            keep_a += 1
            cut += 1
        else:
            break
    return keep_a, keep_b


def score_clip(rec, original, duration, args):
    """Turns stored word timings into a final text plus a verdict."""
    stats = rec.get("w")
    if stats is None:
        return None
    if rec["reason"]:
        return dict(text="", prob=0.0, words_in=len(original), words_out=0,
                    reason=rec["reason"], cut=0)
    a, b = trim_edges(stats, original, duration, args)
    kept = stats[a:b]
    if not kept:
        return dict(text="", prob=0.0, words_in=len(original), words_out=0,
                    reason="no_words_left", cut=len(original))
    probs = [p for p, _, _, _ in kept]
    prob = sum(probs) / len(probs)
    weak_share = sum(1 for p in probs if p < args.min_word_prob) / len(probs)

    reason = ""
    if prob < args.min_clip_prob:
        reason = "low_match"
    elif weak_share > args.max_weak_share:
        reason = "many_weak_words"
    elif rec.get("gap", 0) > args.max_gap:
        reason = "missing_words"
    elif len(kept) < args.min_words:
        reason = "too_few_words"
    return dict(text=" ".join(original[a:b]), prob=prob, words_in=len(original),
                words_out=len(kept), reason=reason, cut=len(original) - len(kept))


# ---------------------------------------------------------------------------
def load_manifest(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def explain(root, clip_id, args):
    """Prints the word by word timings for one clip, so a decision can be checked."""
    man = root / "manifests"
    rec = next((r for r in load_manifest(man / "alignment.jsonl") if r["id"] == clip_id), None)
    clip = next((c for c in load_manifest(man / "train.jsonl") if c["id"] == clip_id), None)
    if rec is None or clip is None:
        sys.exit(f"Clip {clip_id} not found.")
    if not rec.get("w"):
        sys.exit("This clip has no stored word timings.")
    original = clip["text"].split()
    a, b = trim_edges(rec["w"], original, clip["duration"], args)
    log(f"\n{clip_id}  {clip['duration']:.2f} s  |  {clip['text']}\n")
    log(f"  {'word':<20}{'score':>8}{'frames':>8}{'letters':>9}{'room':>7}{'start':>8}{'end':>8}   kept")
    for i, (prob, frames, start, end) in enumerate(rec["w"]):
        room = max(2.0, letter_count(original[i]) * args.min_frames_per_letter)
        log(f"  {original[i][:20]:<20}{prob:>8.3f}{frames:>8}{letter_count(original[i]):>9}"
            f"{room:>7.1f}{start:>8.2f}{end:>8.2f}   {'yes' if a <= i < b else 'NO'}")
    log(f"\n  A word is removed only if score < {args.trim_prob}, frames <= room, "
        f"and it sits within {args.edge_seconds}s of the clip edge.")
    log(f"  Unexplained sound cluster: {rec.get('gap', 0)}")


def rebuild(root, args):
    """Writes the cleaned training list from the alignment results."""
    man = root / "manifests"
    scored = {}
    apath = man / "alignment.jsonl"
    if not apath.exists():
        sys.exit(f"Not found: {apath}. Run the alignment first.")
    for r in load_manifest(apath):
        scored[r["id"]] = r
    train = load_manifest(man / "train.jsonl")

    kept, dropped = [], []
    hours = defaultdict(lambda: [0.0, 0.0])
    reasons = Counter()
    trimmed_clips = 0
    old_format = 0
    for c in train:
        a = scored.get(c["id"])
        if a is None:
            continue  # not aligned yet
        res = score_clip(a, c["text"].split(), c["duration"], args)
        if res is None:
            old_format += 1
            continue
        src = c["source"]
        if res["reason"]:
            dropped.append({**c, "align": {k: v for k, v in a.items() if k != "w"},
                            "drop_reason": res["reason"]})
            hours[src][1] += c["duration"] / 3600
            reasons[res["reason"]] += 1
            continue
        if res["text"] != c["text"]:
            trimmed_clips += 1
        kept.append({**c, "text": res["text"], "text_before_align": c["text"],
                     "align_prob": round(res["prob"], 3), "align_gap": a.get("gap", 0),
                     "words_cut": res["cut"]})
        hours[src][0] += c["duration"] / 3600

    if old_format:
        log(f"\n  {old_format} clips were aligned by an older version and hold no word")
        log("  timings, so they cannot be re-trimmed. Delete alignment.jsonl and align again.")

    with open(man / "train_clean.jsonl", "w", encoding="utf-8") as fh:
        for r in kept:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(man / "train_align_dropped.jsonl", "w", encoding="utf-8") as fh:
        for r in dropped:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    log(f"\n{'source':<16}{'kept h':>10}{'dropped h':>12}{'kept %':>9}")
    for src, (k, d) in sorted(hours.items()):
        share = 100 * k / (k + d) if (k + d) else 0
        log(f"{src:<16}{k:>10.1f}{d:>12.1f}{share:>9.1f}")
    tk = sum(v[0] for v in hours.values())
    td = sum(v[1] for v in hours.values())
    log(f"{'TOTAL':<16}{tk:>10.1f}{td:>12.1f}{100 * tk / (tk + td) if tk + td else 0:>9.1f}")
    log(f"\nClips kept: {len(kept)} ({trimmed_clips} had words trimmed)")
    log(f"Clips dropped: {len(dropped)} " + ", ".join(f"{k}={v}" for k, v in reasons.most_common()))
    log(f"\nWritten: {man / 'train_clean.jsonl'}")


def threshold_report(root, args):
    rows = {r["id"]: r for r in load_manifest(root / "manifests" / "alignment.jsonl")}
    train = load_manifest(root / "manifests" / "train.jsonl")
    scored, missing = [], 0
    for c in train:
        a = rows.get(c["id"])
        if a is None:
            continue
        res = score_clip(a, c["text"].split(), c["duration"], args)
        if res is None:
            missing += 1
            continue
        if res["reason"] in ("", "low_match", "missing_words", "too_few_words"):
            scored.append((res["prob"], a.get("gap", 0), c["duration"], res["cut"]))
    if missing:
        log(f"  {missing} clips are from an older version with no word timings.")
    if not scored:
        return log("Nothing to report yet.")

    total = sum(d for _, _, d, _ in scored) / 3600
    log(f"\nHours kept at each setting (of {total:.1f} h aligned):\n")
    gaps = (2, 6, 15, 10 ** 6)
    log(f"  {'min score':>10}" + "".join(
        f"{('extra<=' + str(g)) if g < 10 ** 6 else 'any extra':>12}" for g in gaps))
    for thr in (0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95):
        cells = [f"{sum(d for p, g, d, _ in scored if p >= thr and g <= lim) / 3600:>12.1f}"
                 for lim in gaps]
        log(f"  {thr:>10.2f}" + "".join(cells))

    vals = sorted(g for _, g, _, _ in scored)

    def pct(p):
        return vals[min(len(vals) - 1, int(len(vals) * p / 100))]

    log("\nCluster sizes across these clips (how many clips sit below each value):")
    log("   50% of clips  75%   90%   95%   99%   worst")
    log(f"   {pct(50):>11}{pct(75):>6}{pct(90):>6}{pct(95):>6}{pct(99):>6}{vals[-1]:>8}")

    cuts = Counter(c for _, _, _, c in scored)
    n = sum(cuts.values())
    log(f"\nWords trimmed per clip, at --trim-prob {args.trim_prob} "
        f"and --max-trim-words {args.max_trim_words}:")
    log("  " + ", ".join(f"{k} cut: {100 * v / n:.0f}%" for k, v in sorted(cuts.items())))
    log("\nPick your numbers, then rebuild (this takes seconds):")
    log("  python data_pipeline/align_clean.py --root E:/AZ_ASR_DATA --rebuild-only \\")
    log("      --min-clip-prob 0.80 --max-gap 6 --trim-prob 0.10 --max-trim-words 1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="AZ_ASR_DATA")
    ap.add_argument("--source", nargs="+", help="only these sources")
    ap.add_argument("--sample", type=int, help="random sample of N clips (for tuning)")
    ap.add_argument("--limit", type=int, help="first N clips only")
    ap.add_argument("--rebuild-only", action="store_true", help="skip alignment, just rebuild")
    ap.add_argument("--report", action="store_true", help="show hours kept at each threshold")
    ap.add_argument("--max-gap", type=float, default=5,
                    help="biggest allowed cluster of unexplained sounds")
    ap.add_argument("--restart", action="store_true", help="ignore previous alignment results")
    ap.add_argument("--device", default=None)
    ap.add_argument("--full-precision", action="store_true",
                    help="slower but safest numerics")
    ap.add_argument("--min-word-prob", type=float, default=0.25)
    ap.add_argument("--min-clip-prob", type=float, default=0.45)
    ap.add_argument("--max-weak-share", type=float, default=0.35)
    ap.add_argument("--edge-seconds", type=float, default=0.5)
    ap.add_argument("--min-words", type=int, default=2)
    ap.add_argument("--trim-prob", type=float, default=0.10,
                    help="a word is treated as absent below this match score")
    ap.add_argument("--max-trim-words", type=int, default=1,
                    help="most words that may be removed from each end")
    ap.add_argument("--min-frames-per-letter", type=float, default=1.6,
                    help="below this, a word looks squashed in, so probably not spoken")
    ap.add_argument("--explain", help="print the word by word timings for one clip id")
    ap.add_argument("--max-seconds", type=float, default=30.0)
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    root = Path(args.root).resolve()
    man = root / "manifests"

    if args.explain:
        return explain(root, args.explain, args)
    if args.report:
        return threshold_report(root, args)
    if args.rebuild_only:
        return rebuild(root, args)

    clips = load_manifest(man / "train.jsonl")
    if args.source:
        clips = [c for c in clips if c["source"] in args.source]
    if args.sample:
        random.seed(0)
        clips = random.sample(clips, min(args.sample, len(clips)))
    if args.limit:
        clips = clips[:args.limit]

    out_path = man / "alignment.jsonl"
    done = set()
    if out_path.exists() and not args.restart:
        for r in load_manifest(out_path):
            done.add(r["id"])
        log(f"Already aligned: {len(done)} clips (delete alignment.jsonl or use --restart to redo)")
    todo = [c for c in clips if c["id"] not in done]
    hours = sum(c["duration"] for c in todo) / 3600
    log(f"To align: {len(todo)} clips, {hours:.1f} hours")
    if not todo:
        return rebuild(root, args)

    import numpy as np
    import soundfile as sf
    import torch
    from tqdm import tqdm
    from transformers import AutoProcessor, Wav2Vec2ForCTC

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}. Loading {MODEL_ID} ({TARGET_LANG}), first run downloads ~4 GB.")
    processor = AutoProcessor.from_pretrained(MODEL_ID, target_lang=TARGET_LANG)
    model = Wav2Vec2ForCTC.from_pretrained(MODEL_ID, target_lang=TARGET_LANG,
                                           ignore_mismatched_sizes=True).to(device).eval()
    half = device == "cuda" and not args.full_precision
    if half:
        model = model.half()
        log("Running in half precision, roughly twice as fast. Use --full-precision to turn off.")
    vocab = processor.tokenizer.get_vocab()
    blank = model.config.pad_token_id or 0
    log(f"Model ready. Alphabet size: {len(vocab)}\n")

    stats = Counter()
    fh = open(out_path, "w" if args.restart else "a", encoding="utf-8")
    for c in tqdm(todo, desc="aligning", unit="clip"):
        rec = dict(id=c["id"], source=c["source"], reason="", gap=0, w=[])
        try:
            if c["duration"] > args.max_seconds:
                rec["reason"] = "too_long"
                raise StopIteration
            wav, sr = sf.read(str(root / c["audio"]), dtype="float32")
            original, groups = prepare_words(c["text"])
            words, ids, owner = [], [], []
            for gi, g in enumerate(groups):
                for sub in g:
                    tid = [vocab[x] for x in to_vocab(sub, vocab)]
                    if tid:
                        words.append(sub)
                        ids.append(tid)
                        owner.append(gi)
            rec["words_in"] = len(original)
            if not any(ids):
                rec["reason"] = "no_usable_text"
                raise StopIteration
            inputs = processor(wav, sampling_rate=sr, return_tensors="pt")
            values = inputs.input_values.to(device)
            with torch.inference_mode():
                logits = model(values.half() if half else values).logits[0].float()
                if half and not torch.isfinite(logits).all():
                    # rare, but half precision can overflow: redo this clip safely
                    logits = model.float()(values).logits[0].float()
                    model.half()
            logp = torch.log_softmax(logits, dim=-1).cpu().numpy()
            timings = word_timings(words, ids, logp, blank)
            if timings is None:
                rec["reason"] = "text_longer_than_audio"
                raise StopIteration
            merged = merge_by_original(timings, owner, original)
            rec["w"] = [[round(m["prob"], 4), m["frames"],
                         round(m["start"], 2) if m["start"] is not None else -1.0,
                         round(m["end"], 2) if m["end"] is not None else -1.0]
                        for m in merged]
            rec["gap"] = uncovered_symbols(merged, logp, blank)
        except StopIteration:
            pass
        except Exception as e:
            rec["reason"] = f"error_{type(e).__name__}"
        stats[rec["reason"] or "aligned"] += 1
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()
    fh.close()

    log("\nResults: " + ", ".join(f"{k}={v}" for k, v in stats.most_common()))
    rebuild(root, args)


if __name__ == "__main__":
    main()