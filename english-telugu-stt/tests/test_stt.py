import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import torch

import stt


class FrameStrideTests(unittest.TestCase):
    def test_strided_audio_and_batches(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "clip.wav"
            with wave.open(str(path), "wb") as audio:
                audio.setnchannels(1)
                audio.setsampwidth(2)
                audio.setframerate(16000)
                audio.writeframes(b"\0\0" * 2000)
            full = stt.read_audio(path)
            self.assertTrue(torch.equal(stt.read_audio(path, 4), full[::4]))
            for shuffle in (False, True):
                inputs, lengths, _ = next(iter(
                    stt.batches([(path, "a", "en")], shuffle=shuffle, frame_stride=4)
                ))
                self.assertTrue(torch.equal(inputs[0], full[::4]))
                self.assertEqual(lengths.tolist(), [len(full[::4])])
            with self.assertRaisesRegex(ValueError, "positive"):
                stt.read_audio(path, 0)

    def test_ctc_preflight_reports_all_failures_and_repeats(self):
        rows = [(Path("a.wav"), "aa", "en"), (Path("b.wav"), "bbb", "en")]
        with patch.object(stt, "read_audio", return_value=torch.zeros(2, 201)):
            with self.assertRaises(ValueError) as error:
                stt.check_ctc_feasibility(rows, 4)
        self.assertIn("a.wav: available=2, required=3", str(error.exception))
        self.assertIn("b.wav: available=2, required=5", str(error.exception))
        self.assertEqual(stt.required_ctc_frames("aa"), 3)

    def test_blank_rate_excludes_padding_and_aggregates_frames(self):
        class FakeModel:
            def eval(self):
                return self

            def __call__(self, inputs, lengths):
                return torch.tensor([
                    [[1.0, 0.0], [1.0, 0.0]],
                    [[0.0, 1.0], [1.0, 0.0]],
                    [[1.0, 0.0], [1.0, 0.0]],
                ])

        rows = [(Path("a"), "a", "en"), (Path("b"), "a", "te")]
        loader = [(torch.zeros(2, 3, 201), torch.tensor([2, 3]), rows)]
        totals = stt.evaluate(FakeModel(), loader, {"a": 1})
        self.assertEqual(totals["en"], [0, 1, 1, 2])
        self.assertEqual(totals["te"], [1, 1, 3, 3])


class NormalizationTests(unittest.TestCase):
    def test_statistics_and_shared_normalization_exclude_padding(self):
        train_a = torch.tensor([[1.0, 7.0], [3.0, 7.0]])
        train_b = torch.tensor([[5.0, 7.0]])
        val = torch.tensor([[9.0, 7.0]])
        data = {
            Path("train_a"): train_a.repeat(1, 101)[:, :201],
            Path("train_b"): train_b.repeat(1, 101)[:, :201],
            Path("val"): val.repeat(1, 101)[:, :201],
        }
        train_rows = [(Path("train_a"), "a", "en"), (Path("train_b"), "a", "te")]
        val_rows = [(Path("val"), "a", "en")]
        with patch.object(stt, "read_audio", side_effect=lambda path, stride: data[path]) as read:
            stats = stt.feature_statistics(train_rows, frame_stride=4)
            self.assertEqual(read.call_count, 2)
            self.assertTrue(torch.allclose(stats["mean"][:2], torch.tensor([3.0, 7.0])))
            self.assertAlmostEqual(stats["std"][0].item(), (8 / 3) ** 0.5, places=6)
            self.assertAlmostEqual(stats["std"][1].item(), 1e-4, places=7)
            train_inputs, lengths, _ = next(iter(
                stt.batches(train_rows, frame_stride=4, normalization=stats)
            ))
            val_inputs, _, _ = next(iter(stt.batches(val_rows, frame_stride=4, normalization=stats)))
            self.assertEqual(lengths.tolist(), [2, 1])
            self.assertEqual(train_inputs[1, 1, 0].item(), 0.0)
            self.assertAlmostEqual(train_inputs[0, 0, 0].item(), -2 / (8 / 3) ** 0.5, places=6)
            self.assertAlmostEqual(val_inputs[0, 0, 0].item(), 6 / (8 / 3) ** 0.5, places=6)
            raw, _, _ = next(iter(stt.batches(val_rows, frame_stride=4)))
            self.assertTrue(torch.equal(raw[0], data[Path("val")]))

    def test_empty_training_set_rejected(self):
        with self.assertRaisesRegex(ValueError, "without TRAIN frames"):
            stt.feature_statistics([])


if __name__ == "__main__":
    unittest.main()
