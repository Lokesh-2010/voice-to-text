# English–Telugu speech-to-text

A from-scratch PyTorch baseline using a CNN–BiLSTM, log-magnitude spectrograms, and character-level CTC.

## Setup and checks

Run from this folder with Python 3.10 or later.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python stt.py smoke
python -m unittest discover -s tests
```

## Train and evaluate

Add verified 16 kHz mono 16-bit PCM WAVs under `data/train/` and `data/val/`. Fill in each split's manifest with the filename relative to its split folder, the verbatim transcript, and the language code (`en` or `te`). Keep evaluation speakers separate from training where possible.

```sh
python stt.py train --epochs 150 --frame-stride 5 --normalize-features --checkpoint baseline.pt
python stt.py predict --checkpoint baseline.pt --restrict-language
```

Normalization statistics and vocabulary are learned from TRAIN. The optional language restriction uses the VAL manifest language label. Omit the flag to see the default bilingual decoding.

## Local experiment results

The local experiment used 47 TRAIN and four held-out VAL recordings. The stride-5 run returned 74.0% English and 77.9% Telugu validation character error rates with language restriction. On TRAIN, it reached 0.4% English and 0.0% Telugu CER with default decoding. The held-out results are based on two clips per language. Audio and model weights are distributed separately from this source tree.

## Optional pretrained bilingual demo

Install FFmpeg and the optional Python dependencies. Use a local Whisper Small
checkpoint and a local copy of the [Swecha Gonthuka ASR model](https://huggingface.co/swechatelangana/swecha-gonthuka-asr).
The demo takes model paths as arguments and processes recordings locally.

```sh
python -m pip install -r requirements-pretrained.txt
python bilingual_demo.py --language en --audio "$ENGLISH_AUDIO" --whisper-checkpoint "$WHISPER_CHECKPOINT"
python bilingual_demo.py --language te --audio "$TELUGU_AUDIO" --swecha-model-dir "$SWECHA_MODEL_DIR"
python bilingual_demo.py --whisper-checkpoint "$WHISPER_CHECKPOINT" --swecha-model-dir "$SWECHA_MODEL_DIR"
```

Set the variables to your local files and model directory. The first two
commands print only the transcript. The last command evaluates both languages
against the supplied VAL manifest. WAV and M4A inputs are supported.

On the same four local validation clips, Whisper Small reached 1.4% English
CER and Swecha Gonthuka reached 1.5% Telugu CER. Each language had two clips
and one punctuation edit. These scores are a small local comparison with the
from-scratch baseline. Fresh demonstration recordings were scored separately.

The demo also reports CER after removing Unicode punctuation from both the
reference and the prediction. It keeps exact CER and displays the original
decoded transcripts. Both languages scored 0.0% with punctuation ignored on
these four clips.
