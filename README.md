# Azerbaijani Speech to Text

Goal: build the most accurate Azerbaijani speech to text system, then extend it into an Azerbaijani chatbot that organisations can train for their own work.

## Project structure

```
az-asr/
  data_pipeline/   scripts that collect and clean speech data
  docs/            guides and rules
  requirements.txt Python packages
```

Folders for training and evaluation will be added as the project grows.

**Data is never stored in this repo.** It lives in a separate folder (for example `D:/AZ_ASR_DATA`).

## Quick start

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python data_pipeline/az_asr_data.py list
```

Full data guide: [docs/DATA_PIPELINE.md](docs/DATA_PIPELINE.md)

## Roadmap

1. Collect and clean all open Azerbaijani speech data
2. Build a private test set and measure current models
3. Fine tune Whisper Large v3 and beat 9.4% WER on FLEURS
4. Collect new phone and spontaneous speech
5. Connect to an Azerbaijani language model
