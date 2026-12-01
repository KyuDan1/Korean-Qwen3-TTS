import json
import tempfile
import unittest
from pathlib import Path

from inference import select_speaker
from finetuning.data_io import load_records


class WorkflowTests(unittest.TestCase):
    def test_speaker_selection_uses_checkpoint_name(self):
        self.assertEqual(select_speaker(["seungyeon"]), "seungyeon")
        with self.assertRaises(ValueError):
            select_speaker(["minji"], "seungyeon")
        with self.assertRaises(ValueError):
            select_speaker(["minji", "dohyun"])

    def test_manifest_paths_and_code_validation(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "sample.wav").touch()
            path = root / "data.jsonl"
            record = {"audio": "sample.wav", "ref_audio": "sample.wav", "text": "안녕하세요.",
                      "audio_codes": [[0] * 16, [2047] * 16]}
            path.write_text(json.dumps(record), encoding="utf-8")
            self.assertEqual(load_records(path, True)[0]["audio"], str(root / "sample.wav"))
            record["audio_codes"][0][0] = 2048
            path.write_text(json.dumps(record), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "audio_codes"):
                load_records(path, True)

    def test_rejects_empty_missing_and_mixed_reference_data(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            path = root / "data.jsonl"
            path.write_text("\n")
            with self.assertRaisesRegex(ValueError, "empty"):
                load_records(path)
            record = {"audio": "absent.wav", "ref_audio": "ref.wav", "text": "예시"}
            path.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "missing"):
                load_records(path)
            for name in ("absent.wav", "ref.wav", "other.wav"):
                (root / name).touch()
            path.write_text(json.dumps(record) + "\n" + json.dumps({**record, "ref_audio": "other.wav"}))
            with self.assertRaisesRegex(ValueError, "same reference"):
                load_records(path)


if __name__ == "__main__":
    unittest.main()
