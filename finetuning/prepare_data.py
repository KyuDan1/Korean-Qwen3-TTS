"""Encode local 24 kHz training audio into Qwen3-TTS 12 Hz audio codes."""
import argparse
import json
from pathlib import Path

from finetuning.data_io import load_records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_jsonl", type=Path, required=True)
    parser.add_argument("--output_jsonl", type=Path, required=True)
    parser.add_argument("--tokenizer_model_path", default="Qwen/Qwen3-TTS-Tokenizer-12Hz")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch_size must be positive")
    if args.input_jsonl.resolve() == args.output_jsonl.resolve():
        parser.error("Input and output files must differ")
    records = load_records(args.input_jsonl)
    import soundfile as sf
    from qwen_tts import Qwen3TTSTokenizer
    for p in {r[k] for r in records for k in ("audio", "ref_audio")}:
        info = sf.info(p)
        if info.samplerate != 24000 or info.channels != 1 or info.frames < 1024:
            raise ValueError(f"Expected nonempty mono 24 kHz audio (at least 1024 samples): {p}")
    tokenizer = Qwen3TTSTokenizer.from_pretrained(args.tokenizer_model_path, device_map=args.device)
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents accidentally overwriting prepared training data.
    with args.output_jsonl.open("x", encoding="utf-8") as out:
        for start in range(0, len(records), args.batch_size):
            batch = records[start:start + args.batch_size]
            encoded = tokenizer.encode([r["audio"] for r in batch])
            for record, codes in zip(batch, encoded.audio_codes):
                out.write(json.dumps({**record, "audio_codes": codes.cpu().tolist()}, ensure_ascii=False) + "\n")
            out.flush()
            print(f"Encoded {min(start + len(batch), len(records))}/{len(records)}", flush=True)


if __name__ == "__main__":
    main()
