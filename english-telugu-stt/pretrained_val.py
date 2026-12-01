"""Evaluate a local pretrained Whisper checkpoint on the VAL manifest."""

import argparse
from collections import Counter
from pathlib import Path
import unicodedata

import torch

from demo_scoring import punctuation_ignored_counts
from stt import distance, load_split


def telugu_script(text):
    converted = []
    for char in text:
        if "\u0900" <= char <= "\u097f":
            candidate = chr(ord(char) + 0x300)
            if unicodedata.name(candidate, "").startswith("TELUGU "):
                char = candidate
        converted.append(char)
    return "".join(converted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--language", choices=("en", "te"), help="Run only this VAL language")
    parser.add_argument("--audio", type=Path, help="Transcribe one recording")
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"Local checkpoint file not found: {args.checkpoint}")
    if args.audio and (not args.language or not args.audio.is_file()):
        parser.error("--audio requires an existing recording and --language")
    import whisper

    torch.set_num_threads(4)
    if args.audio:
        rows = [(args.audio, None, args.language)]
    else:
        rows, _ = load_split("val")
        if args.language:
            rows = [row for row in rows if row[2] == args.language]
            if not rows:
                parser.error(f"The VAL manifest has no {args.language} recordings")
    model = whisper.load_model(str(args.checkpoint), device="cpu")
    errors, characters = Counter(), Counter()
    plain_errors, plain_characters = Counter(), Counter()
    for path, expected, language in rows:
        decoding = {"beam_size": 5, "sample_len": 40} if language == "te" else {}
        result = model.transcribe(
            str(path), language=language, task="transcribe",
            temperature=0.0, fp16=False, condition_on_previous_text=False, **decoding,
        )
        raw = result["text"].strip()
        predicted = unicodedata.normalize("NFC", telugu_script(raw) if language == "te" else raw)
        if expected is None:
            print(predicted or "(empty)")
            return
        edits = distance(expected, predicted)
        errors[language] += edits
        characters[language] += len(expected)
        edits_without_punctuation, length_without_punctuation = punctuation_ignored_counts(expected, predicted)
        plain_errors[language] += edits_without_punctuation
        plain_characters[language] += length_without_punctuation
        print(f"{path.name} ({language})")
        print(f"  Expected:  {expected}")
        print(f"  Predicted: {predicted or '(empty)'}")
        if predicted != raw:
            print(f"  Raw model text: {raw}")
        print(f"  CER: {edits / len(expected):.1%}", flush=True)
    for language in sorted(characters):
        print(f"{language} validation CER: {errors[language] / characters[language]:.1%}")
        if plain_characters[language]:
            print(f"{language} CER ignoring punctuation: {plain_errors[language] / plain_characters[language]:.1%}")


if __name__ == "__main__":
    main()
