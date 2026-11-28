"""Train and evaluate an English–Telugu character CTC baseline."""

import argparse
import csv
import math
import unicodedata
import wave
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
WINDOW = torch.hann_window(400)
VARIANCE_FLOOR = 1e-8


def features(samples):
    if samples.numel() < 400:
        raise ValueError("Audio must contain at least 400 samples")
    spectrum = torch.stft(
        samples, 400, hop_length=160, window=WINDOW, center=False,
        return_complex=True,
    )
    return spectrum.abs().log1p().transpose(0, 1)


def load_split(split, vocabulary=None):
    folder = ROOT / "data" / split
    with (folder / "manifest.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"{split} manifest is empty")
    examples = []
    for row in rows:
        relative = Path(row["audio"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Audio paths must be relative to their split folder")
        for folder_part in (ROOT / "data", folder):
            if folder_part.is_symlink():
                raise ValueError(f"Use a local directory for {folder_part}")
        path = folder / relative
        if any(part.is_symlink() for part in (path, *path.parents) if part.is_relative_to(folder)):
            raise ValueError("Audio paths must not use symlinks")
        transcript = unicodedata.normalize("NFC", row["text"].strip())
        if row["language"] not in {"en", "te"} or not transcript:
            raise ValueError("Each row needs a transcript and language en or te")
        examples.append((path, transcript, row["language"]))
    if vocabulary is None:
        vocabulary = {char: i for i, char in enumerate(
            sorted(set("".join(text for _, text, _ in examples))), start=1
        )}
    return examples, vocabulary


def read_audio(path, frame_stride=1):
    if frame_stride < 1:
        raise ValueError("Frame stride must be positive")
    with wave.open(str(path), "rb") as audio:
        if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (16000, 1, 2):
            raise ValueError(f"{path} must be 16 kHz mono 16-bit PCM WAV")
        raw = bytearray(audio.readframes(audio.getnframes()))
    if len(raw) < 800:
        raise ValueError(f"{path} must contain at least 400 samples")
    return features(torch.frombuffer(raw, dtype=torch.int16).float().div(32768))[::frame_stride]


def feature_statistics(examples, frame_stride=1):
    count = 0
    mean = torch.zeros(201, dtype=torch.float64)
    m2 = torch.zeros_like(mean)
    for path, _, _ in examples:
        frames = read_audio(path, frame_stride).double()
        frame_count = len(frames)
        frame_mean = frames.mean(dim=0)
        delta = frame_mean - mean
        total = count + frame_count
        m2 += ((frames - frame_mean) ** 2).sum(dim=0) + delta.square() * count * frame_count / total
        mean += delta * frame_count / total
        count = total
    if not count:
        raise ValueError("Cannot compute feature statistics without TRAIN frames")
    return {"mean": mean.float(), "std": (m2 / count).clamp_min(VARIANCE_FLOOR).sqrt().float()}


def batches(examples, shuffle=False, frame_stride=1, normalization=None):
    def collate(rows):
        audio = [read_audio(path, frame_stride) for path, _, _ in rows]
        if normalization is not None:
            audio = [(item - normalization["mean"]) / normalization["std"] for item in audio]
        lengths = torch.tensor([len(item) for item in audio])
        return pad_sequence(audio, batch_first=True), lengths, rows

    return DataLoader(examples, batch_size=4, shuffle=shuffle, collate_fn=collate)


class AcousticModel(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.conv = nn.Conv1d(201, 64, kernel_size=5, padding=2)
        self.encoder = nn.LSTM(64, 64, batch_first=True, bidirectional=True)
        self.classifier = nn.Linear(128, classes)

    def forward(self, inputs, lengths):
        hidden = self.conv(inputs.transpose(1, 2)).relu().transpose(1, 2)
        packed = pack_padded_sequence(hidden, lengths, batch_first=True, enforce_sorted=False)
        encoded, _ = self.encoder(packed)
        frames, _ = pad_packed_sequence(encoded, batch_first=True)
        return self.classifier(frames).log_softmax(-1).transpose(0, 1)


def required_ctc_frames(target):
    return len(target) + sum(a == b for a, b in zip(target, target[1:]))


def check_ctc_feasibility(examples, frame_stride):
    failures = []
    for path, transcript, _ in examples:
        available = len(read_audio(path, frame_stride))
        required = required_ctc_frames(transcript)
        if available < required:
            failures.append(f"{path.name}: available={available}, required={required}")
    if failures:
        raise ValueError("TRAIN clips have too few frames for CTC:\n" + "\n".join(failures))


def ctc_loss(output, lengths, transcripts, vocabulary):
    targets = [[vocabulary[char] for char in text] for text in transcripts]
    for target, frames in zip(targets, lengths.tolist()):
        if required_ctc_frames(target) > frames:
            raise ValueError("Transcript is too long for its audio under CTC")
    return nn.functional.ctc_loss(
        output, torch.tensor([token for target in targets for token in target]),
        lengths, torch.tensor([len(target) for target in targets]), blank=0,
    )


def decode(tokens, symbols):
    chars = []
    previous = 0
    for token in tokens:
        if token and token != previous:
            chars.append(symbols[token])
        previous = token
    return "".join(chars)


def distance(reference, prediction):
    row = list(range(len(prediction) + 1))
    for i, expected in enumerate(reference, start=1):
        next_row = [i]
        for j, actual in enumerate(prediction, start=1):
            next_row.append(min(next_row[-1] + 1, row[j] + 1, row[j - 1] + (expected != actual)))
        row = next_row
    return row[-1]


@torch.no_grad()
def predictions(model, loader, vocabulary, restrict_language=False):
    model.eval()
    symbols = {index: char for char, index in vocabulary.items()}
    allowed_ids = {}
    if restrict_language:
        for language, script in (("en", "LATIN"), ("te", "TELUGU")):
            allowed_ids[language] = torch.tensor([0] + [
                index for index, char in symbols.items()
                if unicodedata.category(char)[0] not in {"L", "M"}
                or unicodedata.name(char, "").startswith(script + " ")
            ])
    for inputs, lengths, rows in loader:
        batch_scores = model(inputs, lengths).transpose(0, 1)
        for scores, length, row in zip(batch_scores, lengths, rows):
            scores = scores[:length]
            if restrict_language:
                allowed = allowed_ids[row[2]]
                valid = allowed[scores[:, allowed].argmax(-1)]
            else:
                valid = scores.argmax(-1)
            hypothesis = decode(valid.tolist(), symbols)
            yield row, hypothesis, (valid == 0).sum().item(), valid.numel()


def evaluate(model, loader, vocabulary):
    totals = {"en": [0, 0, 0, 0], "te": [0, 0, 0, 0]}
    for (_, reference, language), hypothesis, blanks, frames in predictions(model, loader, vocabulary):
        totals[language][0] += distance(reference, hypothesis)
        totals[language][1] += len(reference)
        totals[language][2] += blanks
        totals[language][3] += frames
    return totals


def predict_validation(checkpoint, restrict_language=False):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    vocabulary = saved["vocabulary"]
    model = AcousticModel(len(vocabulary) + 1)
    model.load_state_dict(saved["model"])
    rows, _ = load_split("val", vocabulary)
    loader = batches(rows, frame_stride=saved.get("frame_stride", 1),
                     normalization=saved.get("normalization"))
    for (path, reference, language), hypothesis, blanks, frames in predictions(
        model, loader, vocabulary, restrict_language=restrict_language
    ):
        print(f"{path.name} ({language})")
        print(f"  Expected:  {reference}")
        print(f"  Predicted: {hypothesis or '(empty)'}")
        print(f"  CER: {distance(reference, hypothesis) / len(reference):.1%}; "
              f"blank frames: {blanks / frames:.1%}")


def train(epochs, checkpoint, frame_stride=1, normalize_features=False):
    if epochs < 1:
        raise ValueError("Epoch count must be positive")
    if frame_stride < 1:
        raise ValueError("Frame stride must be positive")
    if checkpoint.exists():
        raise FileExistsError(checkpoint)
    train_rows, vocabulary = load_split("train")
    val_rows, _ = load_split("val", vocabulary)
    check_ctc_feasibility(train_rows, frame_stride)
    normalization = feature_statistics(train_rows, frame_stride) if normalize_features else None
    model = AcousticModel(len(vocabulary) + 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    train_loader = batches(train_rows, shuffle=True, frame_stride=frame_stride,
                           normalization=normalization)
    val_loader = batches(val_rows, frame_stride=frame_stride, normalization=normalization)
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for inputs, lengths, rows in train_loader:
            optimizer.zero_grad()
            loss = ctc_loss(model(inputs, lengths), lengths, [row[1] for row in rows], vocabulary)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite CTC loss")
            loss.backward()
            optimizer.step()
            total += loss.item()
        metrics = evaluate(model, val_loader, vocabulary)
        print(f"Epoch {epoch} | mean batch loss {total / len(train_loader):.4f}")
        for language, (errors, chars, blanks, frames) in metrics.items():
            if chars:
                print(f"  {language} validation CER {errors / chars:.1%}; "
                      f"blank frames {blanks / frames:.1%}")
    with checkpoint.open("xb") as stream:
        torch.save({"model": model.state_dict(), "vocabulary": vocabulary,
                    "frame_stride": frame_stride, "normalization": normalization}, stream)


def smoke():
    vocabulary = {"a": 1, "అ": 2}
    audio = [features(torch.sin(torch.arange(size) * math.pi / 40)) for size in (1600, 2240)]
    lengths = torch.tensor([len(item) for item in audio])
    model = AcousticModel(3)
    optimizer = torch.optim.Adam(model.parameters())
    output = model(pad_sequence(audio, batch_first=True), lengths)
    loss = ctc_loss(output, lengths, ["aa", "అ"], vocabulary)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    optimizer.step()
    assert decode([1, 1, 0, 1, 2], {1: "a", 2: "అ"}) == "aaఅ"
    assert distance("abc", "ac") == 1
    print(f"Synthetic audio, forward pass, CTC backward pass and decoding passed. Loss {loss.item():.4f}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    subcommands.add_parser("smoke")
    prediction = subcommands.add_parser("predict", help="Show predictions for the VAL manifest")
    prediction.add_argument("--checkpoint", type=Path, required=True)
    prediction.add_argument("--restrict-language", action="store_true",
                            help="Restrict letters to the known language in the VAL manifest")
    training = subcommands.add_parser("train")
    training.add_argument("--epochs", type=int, default=5)
    training.add_argument("--checkpoint", type=Path, default=ROOT / "baseline.pt")
    training.add_argument("--frame-stride", type=int, default=1)
    training.add_argument("--normalize-features", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(0)
    if args.command == "smoke":
        smoke()
    elif args.command == "predict":
        predict_validation(args.checkpoint, args.restrict_language)
    else:
        train(args.epochs, args.checkpoint, args.frame_stride, args.normalize_features)
