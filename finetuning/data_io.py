"""Validate local single-speaker training manifests without loading model weights."""
import json
from pathlib import Path


def load_records(path, require_codes=False):
    path = Path(path).resolve()
    records = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        for key in ("text", "audio", "ref_audio"):
            if not isinstance(record.get(key), str) or not record[key].strip():
                raise ValueError(f"Line {line_no}: {key} must be a nonempty string")
        for key in ("audio", "ref_audio"):
            p = Path(record[key]).expanduser()
            if not p.is_absolute():
                p = path.parent / p
            p = p.resolve()
            if not p.is_file():
                raise ValueError(f"Line {line_no}: missing {key}: {p}")
            record[key] = str(p)
        if require_codes:
            codes = record.get("audio_codes")
            if not isinstance(codes, list) or not codes:
                raise ValueError(f"Line {line_no}: missing audio_codes; run prepare_data first")
            if any(not isinstance(row, list) or len(row) != 16 or
                   any(type(v) is not int or not 0 <= v < 2048 for v in row) for row in codes):
                raise ValueError(f"Line {line_no}: audio_codes must have shape [frames, 16], values 0..2047")
        records.append(record)
    if not records:
        raise ValueError("Training manifest is empty")
    if len({r["ref_audio"] for r in records}) != 1:
        raise ValueError("Use the same reference audio in every row for this single-speaker recipe")
    return records
