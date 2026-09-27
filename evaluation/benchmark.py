#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
benchmark.py

Measures how well speech to text models do on your Azerbaijani test set.

It reports:
  WER  word error rate, the main score
  CER  character error rate
  plus a breakdown of where the mistakes come from (names, numbers,
  Azerbaijani letters like ə ğ ı, or other)

Examples:
  python evaluation/benchmark.py --root E:/AZ_ASR_DATA --models openai/whisper-small --limit 50
  python evaluation/benchmark.py --root E:/AZ_ASR_DATA
  python evaluation/benchmark.py --root E:/AZ_ASR_DATA --models openai/whisper-large-v3
  python evaluation/benchmark.py --root E:/AZ_ASR_DATA --models facebook/mms-1b-all --backend ctc
"""

import argparse
import json
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

DEFAULT_MODELS = ["openai/whisper-small", "openai/whisper-medium", "openai/whisper-large-v3"]
AZ_ONLY_LETTERS = "əğıöşüçİ"

# ---------------------------------------------------------------------------
# Azerbaijani numbers: 25 -> iyirmi beş
# Both the reference and the model output go through this, so scoring is fair.
# ---------------------------------------------------------------------------
ONES = ["", "bir", "iki", "üç", "dörd", "beş", "altı", "yeddi", "səkkiz", "doqquz"]
TENS = ["", "on", "iyirmi", "otuz", "qırx", "əlli", "altmış", "yetmiş", "səksən", "doxsan"]
SCALES = [(10 ** 12, "trilyon"), (10 ** 9, "milyard"), (10 ** 6, "milyon"), (1000, "min")]


def number_to_az(n):
    if n == 0:
        return "sıfır"
    if n < 0:
        return "mənfi " + number_to_az(-n)
    parts = []
    for value, name in SCALES:
        if n >= value:
            count = n // value
            n %= value
            head = number_to_az(count)
            if not (value == 1000 and count == 1):
                parts.append(head)
            parts.append(name)
    if n >= 100:
        hundreds = n // 100
        n %= 100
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
        digits = m.group(0).replace(".", "").replace(",", "").replace(" ", "")
        if not digits.isdigit() or len(digits) > 15:
            return m.group(0)
        return " " + number_to_az(int(digits)) + " "
    return re.sub(r"\d[\d.,]*", repl, text)


# ---------------------------------------------------------------------------
# Text normalisation, the same rules for every model
# ---------------------------------------------------------------------------
SCHWA_FIX = str.maketrans({"\u04d9": "ə", "\u04d8": "Ə", "\u01dd": "ə", "\u018e": "Ə"})
FOLD = str.maketrans({"ə": "e", "ğ": "g", "ı": "i", "ö": "o", "ş": "s", "ü": "u", "ç": "c"})


def az_lower(s):
    return s.replace("I", "ı").replace("İ", "i").lower()


def normalize(text):
    s = unicodedata.normalize("NFC", text or "").translate(SCHWA_FIX)
    s = s.replace("\u0307", "")
    s = expand_numbers(s)
    s = az_lower(s)
    s = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in s)
    return re.sub(r"\s+", " ", s).strip()


def fold(word):
    """Removes Azerbaijani letters, so 'gəlmişəm' and 'gelmisem' look the same."""
    return word.translate(FOLD)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def align(ref, hyp):
    """Classic edit distance with backtracking. Returns a list of operations."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            ops.append(("ok" if ref[i - 1] == hyp[j - 1] else "sub", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            ops.append(("del", ref[i - 1], ""))
            i -= 1
        else:
            ops.append(("ins", "", hyp[j - 1]))
            j -= 1
    return ops[::-1]


def classify(op, ref_word, hyp_word, capitalised):
    """Says what kind of mistake this is."""
    if any(ch.isdigit() for ch in ref_word) or ref_word in capitalised.get("numbers", set()):
        return "number"
    if hyp_word and fold(ref_word) == fold(hyp_word):
        return "az_letter"
    if ref_word in capitalised.get("names", set()):
        return "name"
    return "other"


def mark_special_words(raw_text):
    """Finds names (capitalised inside the sentence) and number words, before normalising."""
    names, numbers = set(), set()
    words = re.findall(r"\S+", raw_text or "")
    for k, w in enumerate(words):
        clean = re.sub(r"[^\w\u0259\u011f\u0131\u00f6\u015f\u00fc\u00e7]", "", w, flags=re.UNICODE)
        if not clean:
            continue
        if any(ch.isdigit() for ch in clean):
            numbers.update(normalize(clean).split())
        elif k > 0 and clean[:1] == az_lower(clean[:1]).upper() and clean[:1] != az_lower(clean[:1]):
            names.add(az_lower(clean))
    return {"names": names, "numbers": numbers}


def score_pair(raw_ref, hyp):
    ref_n, hyp_n = normalize(raw_ref), normalize(hyp)
    ref_w, hyp_w = ref_n.split(), hyp_n.split()
    special = mark_special_words(raw_ref)
    ops = align(ref_w, hyp_w)
    errors = Counter()
    kinds = Counter()
    for op, r, h in ops:
        if op == "ok":
            continue
        errors[op] += 1
        kinds[classify(op, r, h, special)] += 1
    ref_c, hyp_c = list(ref_n.replace(" ", "")), list(hyp_n.replace(" ", ""))
    char_errs = sum(1 for op, _, _ in align(ref_c, hyp_c) if op != "ok")
    return dict(ref=ref_n, hyp=hyp_n, ref_words=len(ref_w), ref_chars=len(ref_c),
                word_errors=sum(errors.values()), char_errors=char_errs,
                sub=errors["sub"], dele=errors["del"], ins=errors["ins"], kinds=dict(kinds))


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
class WhisperRunner:
    def __init__(self, model_id, device, dtype):
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_id, torch_dtype=dtype, low_cpu_mem_usage=True).to(device)
        self.model.eval()
        self.device, self.dtype, self.torch = device, dtype, torch

    def transcribe(self, wav, sr):
        inputs = self.processor(wav, sampling_rate=sr, return_tensors="pt")
        feats = inputs.input_features.to(self.device, self.dtype)
        with self.torch.no_grad():
            ids = self.model.generate(feats, language="az", task="transcribe",
                                      max_new_tokens=220, num_beams=1)
        return self.processor.batch_decode(ids, skip_special_tokens=True)[0].strip()


class CTCRunner:
    """For models like facebook/mms-1b-all."""

    def __init__(self, model_id, device, dtype, target_lang=None):
        import torch
        from transformers import AutoModelForCTC, AutoProcessor
        kw = {}
        if target_lang:
            kw = dict(target_lang=target_lang, ignore_mismatched_sizes=True)
        self.processor = AutoProcessor.from_pretrained(model_id, **(
            dict(target_lang=target_lang) if target_lang else {}))
        self.model = AutoModelForCTC.from_pretrained(model_id, **kw).to(device)
        self.model.eval()
        self.device, self.torch = device, torch

    def transcribe(self, wav, sr):
        inputs = self.processor(wav, sampling_rate=sr, return_tensors="pt")
        with self.torch.no_grad():
            logits = self.model(inputs.input_values.to(self.device)).logits
        ids = self.torch.argmax(logits, dim=-1)
        return self.processor.batch_decode(ids)[0].strip()


class DummyRunner:
    """Copies the reference back. Only for testing that the script runs."""

    def __init__(self, *a, **k):
        self.current = ""

    def transcribe(self, wav, sr):
        return self.current


# ---------------------------------------------------------------------------
def load_clips(root, split, limit):
    path = root / "manifests" / f"{split}.jsonl"
    if not path.exists():
        sys.exit(f"Not found: {path}")
    clips = [json.loads(line) for line in open(path, encoding="utf-8")]
    clips.sort(key=lambda r: r["id"])
    return clips[:limit] if limit else clips


def run_model(model_id, backend, clips, root, device, dtype, target_lang):
    import soundfile as sf
    from tqdm import tqdm

    if backend == "dummy":
        runner = DummyRunner()
    elif backend == "ctc":
        runner = CTCRunner(model_id, device, dtype, target_lang)
    else:
        runner = WhisperRunner(model_id, device, dtype)

    results = []
    t0 = time.time()
    audio_seconds = 0.0
    for c in tqdm(clips, desc=model_id.split("/")[-1], unit="clip"):
        wav, sr = sf.read(str(root / c["audio"]), dtype="float32")
        audio_seconds += len(wav) / sr
        if backend == "dummy":
            runner.current = c["text"]
        try:
            hyp = runner.transcribe(wav, sr)
        except Exception as e:
            hyp = ""
            tqdm.write(f"  failed on {c['id']}: {type(e).__name__}: {e}")
        r = score_pair(c["text"], hyp)
        r["id"], r["source"], r["duration"] = c["id"], c["source"], c["duration"]
        results.append(r)
    elapsed = time.time() - t0
    return results, elapsed, audio_seconds


def summarise(results):
    words = sum(r["ref_words"] for r in results)
    chars = sum(r["ref_chars"] for r in results)
    werr = sum(r["word_errors"] for r in results)
    cerr = sum(r["char_errors"] for r in results)
    kinds = Counter()
    for r in results:
        kinds.update(r["kinds"])
    total_kind = sum(kinds.values()) or 1
    return dict(
        clips=len(results), words=words,
        wer=100 * werr / max(words, 1), cer=100 * cerr / max(chars, 1),
        sub=sum(r["sub"] for r in results), dele=sum(r["dele"] for r in results),
        ins=sum(r["ins"] for r in results),
        kinds={k: round(100 * v / total_kind, 1) for k, v in kinds.most_common()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="AZ_ASR_DATA")
    ap.add_argument("--split", default="test_fleurs")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--backend", default="whisper", choices=["whisper", "ctc", "dummy"])
    ap.add_argument("--target-lang", default=None, help="for MMS, e.g. azj-script_latin")
    ap.add_argument("--limit", type=int, default=None, help="use only the first N clips")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    root = Path(args.root).resolve()
    clips = load_clips(root, args.split, args.limit)
    audio_h = sum(c["duration"] for c in clips) / 3600
    print(f"Test set: {args.split}, {len(clips)} clips, {audio_h:.2f} hours\n")

    device, dtype = "cpu", None
    if args.backend != "dummy":
        import torch
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if device == "cuda" else torch.float32
        print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))
        if device == "cpu":
            print("Warning: no GPU found, this will be very slow.\n")

    out_dir = root / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    table = []
    for model_id in args.models:
        results, elapsed, audio_s = run_model(model_id, args.backend, clips, root,
                                              device, dtype, args.target_lang)
        s = summarise(results)
        s["model"] = model_id
        s["minutes"] = round(elapsed / 60, 1)
        s["speed"] = round(audio_s / elapsed, 1) if elapsed else 0
        table.append(s)
        tag = model_id.replace("/", "__")
        with open(out_dir / f"{tag}__{args.split}.jsonl", "w", encoding="utf-8") as fh:
            for r in results:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"\n{model_id}")
        print(f"  WER {s['wer']:.2f}%   CER {s['cer']:.2f}%   "
              f"{s['minutes']} min, {s['speed']}x faster than real time")
        print(f"  substitutions {s['sub']}, deletions {s['dele']}, insertions {s['ins']}")
        print(f"  error types: " + ", ".join(f"{k} {v}%" for k, v in s["kinds"].items()))

    print("\n" + "=" * 62)
    print(f"{'model':<34}{'WER %':>9}{'CER %':>9}{'min':>8}")
    for s in sorted(table, key=lambda x: x["wer"]):
        print(f"{s['model']:<34}{s['wer']:>9.2f}{s['cer']:>9.2f}{s['minutes']:>8}")
    with open(out_dir / f"summary__{args.split}.json", "w", encoding="utf-8") as fh:
        json.dump(table, fh, ensure_ascii=False, indent=2)
    print(f"\nDetails saved in {out_dir}")


if __name__ == "__main__":
    main()