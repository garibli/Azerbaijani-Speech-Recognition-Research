# Azerbaijani ASR Data Collector

One script that downloads every open Azerbaijani speech dataset, converts all audio to the same format, cleans the text, and builds one combined dataset with safe train, dev and test files.

## 1. Before you start

**Disk space.** You need about **250 GB free**. The raw downloads are around 80 to 120 GB (LocalDoc alone is 38.5 GB), and the converted audio adds about 50 GB. If your laptop drive is small, use an external SSD and point `--root` to it.

**Power.** Keep the laptop plugged in. Everything can resume if it stops, but a dying battery halfway through a big download is annoying.

**Time.** Downloading depends on your internet. Converting the audio takes several hours on a laptop CPU. Running it overnight is a good idea.

## 2. Setup (Windows)

Install Python 3.10 or newer, then open a terminal in the repo folder:

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
winget install ffmpeg
```

Close and reopen the terminal after installing ffmpeg so it is found.

Then log in to Hugging Face (free account):

```
hf auth login
```

On older versions the command is `huggingface-cli login`. Paste a token from https://huggingface.co/settings/tokens (read access is enough).

## 3. Accept dataset terms

Some datasets are gated. Open each page while logged in and click accept if asked:

* https://huggingface.co/datasets/disco-eth/WorldSpeech
* https://huggingface.co/datasets/LocalDoc/azerbaijani_asr
* https://huggingface.co/datasets/interneuronai/azspeech
* https://huggingface.co/datasets/google/fleurs

If one is still blocked, the script prints a clear message and moves on to the next source.

## 4. Manual step: Common Voice

Since October 2025, Common Voice is only available through Mozilla Data Collective.

1. Sign in at https://mozilladatacollective.com
2. Find Common Voice, accept the terms, and download the **Azerbaijani (az)** archive.
3. Put the archive file (no need to unzip) in `AZ_ASR_DATA/raw/common_voice/`

## 5. Run it

See all sources first:

```
python data_pipeline/az_asr_data.py list
```

Run everything:

```
python data_pipeline/az_asr_data.py all --root D:/AZ_ASR_DATA
```

Or step by step:

```
python data_pipeline/az_asr_data.py download --root D:/AZ_ASR_DATA
python data_pipeline/az_asr_data.py prepare  --root D:/AZ_ASR_DATA --workers 6
python data_pipeline/az_asr_data.py combine  --root D:/AZ_ASR_DATA
```

Only some sources:

```
python data_pipeline/az_asr_data.py all --root D:/AZ_ASR_DATA --only fleurs yodas common_voice
```

If anything stops, just run the same command again. Finished downloads and converted clips are skipped.

**Tip:** start with `--only fleurs yodas` as a quick test. When that works, run everything.

## 6. What you get

```
AZ_ASR_DATA/
  raw/          original files, untouched
  processed/    every clip as 16 kHz mono FLAC, one manifest per source
  manifests/    the final combined files
```

Files in `manifests/`:

| File | What it is |
|---|---|
| `train.jsonl` | clean training clips from all sources |
| `train_commercial.jsonl` | only clips whose licence allows a paid product |
| `dev.jsonl` | FLEURS dev + Common Voice dev, for checking during training |
| `test_fleurs.jsonl` | FLEURS test. **Never train on this.** |
| `test_cv.jsonl` | Common Voice test. **Never train on this.** |
| `unlabeled.jsonl` | audio without text (VoxLingua), for self training later |
| `azb.jsonl` | South Azerbaijani (Arabic script), kept apart |
| `rejected.jsonl` | clips removed, with the reason in `flags` |
| `all.jsonl` | everything, with flags and final split |
| `summary.csv` | hours per source and split, with licences |

Each line looks like this:

```json
{"id": "localdoc_...", "source": "localdoc", "audio": "processed/localdoc/audio/3f/localdoc_....flac",
 "duration": 4.21, "text": "Salam, necəsən?", "text_norm": "salam necəsən",
 "text_raw": "...", "license": "...", "commercial_ok": false, "flags": [], "split": "train"}
```

## 7. What the cleaning does

**Text fixes:** fixes the broken dotted i found in about 10% of FLEURS, turns Cyrillic ә into Azerbaijani ə, removes invisible characters, and uses Azerbaijani rules for lowercase (I becomes ı, İ becomes i).

**Removed from training (blocking flags):**

* `leak_eval_text`: same sentence as a test or dev clip
* `eval_speaker`: same Common Voice speaker as a test or dev clip
* `duplicate`: same text and same length as a clip already kept (better source wins)
* `empty_text`, `too_short` (under 0.5 s), `too_long` (over 30 s)
* `bad_speech_rate`: text length doesn't match audio length, usually a wrong transcript
* `has_cyrillic`, `has_arabic`: wrong script in North Azerbaijani text

**Kept but marked:**

* `has_digits`: text has numbers like "25". We will convert these to words later with proper Azerbaijani rules.

## 8. After the first run

1. Open `summary.csv` and check the hours per source.
2. Open `rejected.jsonl` and read 20 random rejected clips. Make sure good clips aren't being thrown away.
3. Listen to 10 random clips from each source in `train.jsonl`. You will quickly see which sources are clean and which are messy.
4. Apply for the full interneuronai/azspeech academic set with your university email.

## Not openly downloadable

Run `python data_pipeline/az_asr_data.py list` to see these, with who to contact:

* Emergency call centre corpus (80 h real phone calls) from ATL Tech, ADA University and AzTU
* interneuronai/azspeech full set (~400 h academic)
* CMU Wilderness AZEBSA (audio restricted)
* Kartal-Ol AZB Gold Testset (audio not released)
