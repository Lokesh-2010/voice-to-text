"""Transcribe English or Telugu with local pretrained models."""

import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", choices=("en", "te"), help="Choose the model for one recording")
    parser.add_argument("--audio", type=Path, help="Transcribe one local audio file")
    parser.add_argument("--whisper-checkpoint", type=Path, help="Path to a local Whisper checkpoint")
    parser.add_argument("--swecha-model-dir", type=Path, help="Path to a local Swecha checkpoint directory")
    args = parser.parse_args()
    if (args.audio is None) != (args.language is None):
        parser.error("--audio and --language must be supplied together")
    if args.audio and not args.audio.is_file():
        parser.error(f"Audio file not found: {args.audio}")

    languages = (args.language,) if args.language else ("en", "te")
    if "en" in languages and (not args.whisper_checkpoint or not args.whisper_checkpoint.is_file()):
        parser.error("English requires --whisper-checkpoint pointing to a local checkpoint file")
    if "te" in languages and (not args.swecha_model_dir or not args.swecha_model_dir.is_dir()):
        parser.error("Telugu requires --swecha-model-dir pointing to a local model directory")

    for language in languages:
        if language == "en":
            command = [sys.executable, str(ROOT / "pretrained_val.py"), "--language", "en",
                       "--checkpoint", str(args.whisper_checkpoint)]
        else:
            command = [sys.executable, str(ROOT / "swecha_val.py"),
                       "--model-dir", str(args.swecha_model_dir)]
        if args.audio:
            command.extend(("--audio", str(args.audio)))
        status = subprocess.run(command).returncode
        if status:
            return status
    return 0


if __name__ == "__main__":
    sys.exit(main())
