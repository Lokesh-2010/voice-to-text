"""Score a local Swecha Gonthuka ASR checkpoint on Telugu VAL clips."""
import argparse
import unicodedata
import subprocess
from pathlib import Path

import torch
from transformers import AutoModelForCTC, AutoProcessor

from demo_scoring import punctuation_ignored_counts
from stt import distance, load_split


def load_samples(path):
    try:
        audio = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0",
             "-ac", "1", "-ar", "16000", "-f", "s16le", "-c:a", "pcm_s16le", "pipe:1"],
            capture_output=True, check=True,
        )
    except FileNotFoundError:
        raise SystemExit("FFmpeg is required to read audio. Install it and retry.") from None
    except subprocess.CalledProcessError as error:
        detail = error.stderr.decode(errors="replace").strip()
        raise SystemExit(f"Could not read {path.name}: {detail}") from None
    if not audio.stdout:
        raise SystemExit(f"No audio samples found in {path.name}")
    return torch.frombuffer(bytearray(audio.stdout), dtype=torch.int16).float().div(32768).numpy()


def transcribe(path, processor, model):
    inputs = processor(load_samples(path), sampling_rate=16000, return_tensors="pt")
    tokens = model(**inputs).logits.argmax(dim=-1)
    return unicodedata.normalize("NFC", processor.batch_decode(tokens)[0].strip())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--audio", type=Path, help="Transcribe one recording, such as WAV or M4A")
    args = parser.parse_args()
    if args.audio and not args.audio.is_file():
        parser.error(f"Recording not found: {args.audio}")
    torch.set_num_threads(4)
    processor = AutoProcessor.from_pretrained(args.model_dir, local_files_only=True)
    model = AutoModelForCTC.from_pretrained(args.model_dir, local_files_only=True, use_safetensors=True)
    model.eval()
    if args.audio:
        print(transcribe(args.audio, processor, model) or "(empty)")
        return
    errors = characters = 0
    plain_errors = plain_characters = 0
    rows, _ = load_split("val")
    for path, expected, language in rows:
        if language != "te":
            continue
        predicted = transcribe(path, processor, model)
        edits = distance(expected, predicted)
        errors += edits
        characters += len(expected)
        edits_without_punctuation, length_without_punctuation = punctuation_ignored_counts(expected, predicted)
        plain_errors += edits_without_punctuation
        plain_characters += length_without_punctuation
        print(f"{path.name} ({language})")
        print(f"  Expected:  {expected}")
        print(f"  Predicted: {predicted or '(empty)'}")
        print(f"  CER: {edits / len(expected):.1%}")
    if not characters:
        parser.error("The VAL manifest contains no Telugu references")
    print(f"Telugu validation CER: {errors / characters:.1%}")
    if plain_characters:
        print(f"Telugu CER ignoring punctuation: {plain_errors / plain_characters:.1%}")


if __name__ == "__main__":
    main()
