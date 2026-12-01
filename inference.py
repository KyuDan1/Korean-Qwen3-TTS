"""Synthesize Korean speech from a published or local custom-voice checkpoint."""
import argparse
import json
from pathlib import Path


def select_speaker(speakers, requested=None):
    speakers = list(speakers or [])
    if requested is not None:
        if requested not in speakers:
            raise ValueError(f"Unknown speaker {requested!r}; available: {speakers}")
        return requested
    if len(speakers) != 1:
        raise ValueError(f"Specify --speaker; available: {speakers}")
    return speakers[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Kyudan/Qwen3-TTS-12Hz-1.7B-Korean-minji")
    parser.add_argument("--speaker", help="Automatically selected for single-speaker models")
    text = parser.add_mutually_exclusive_group()
    text.add_argument("--text")
    text.add_argument("--text-file", type=Path, help="UTF-8 input")
    parser.add_argument("--output", type=Path, default=Path("outputs/speech.wav"))
    parser.add_argument("--device", default="auto", help="auto, cuda:0, or cpu")
    parser.add_argument("--dtype", choices=["auto", "float32", "bfloat16", "float16"], default="auto")
    parser.add_argument("--attn-implementation", choices=["sdpa", "eager", "flash_attention_2"], default="sdpa")
    parser.add_argument("--instruct", default="")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--list-models", action="store_true")
    args = parser.parse_args()
    if args.list_models:
        print(Path(__file__).with_name("models.json").read_text(encoding="utf-8"))
        return
    content = args.text_file.read_text(encoding="utf-8") if args.text_file else args.text
    if not content or not content.strip():
        parser.error("Provide nonempty --text or --text-file")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")

    import numpy as np
    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel

    device = ("cuda:0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    dtype = args.dtype
    if dtype == "auto":
        dtype = "bfloat16" if device.startswith("cuda") and torch.cuda.is_bf16_supported() else ("float16" if device.startswith("cuda") else "float32")
    if args.attn_implementation == "flash_attention_2" and (not device.startswith("cuda") or dtype == "float32"):
        parser.error("FlashAttention 2 needs CUDA and float16/bfloat16")
    torch.manual_seed(args.seed)
    model = Qwen3TTSModel.from_pretrained(
        args.model, device_map=device, dtype=getattr(torch, dtype),
        attn_implementation=args.attn_implementation,
    )
    speaker = select_speaker(model.get_supported_speakers(), args.speaker)
    wavs, sample_rate = model.generate_custom_voice(
        text=content.strip(), language="Korean", speaker=speaker,
        instruct=args.instruct, non_streaming_mode=True,
        max_new_tokens=args.max_new_tokens,
    )
    wav = np.asarray(wavs[0])
    if wav.size == 0 or not np.isfinite(wav).all():
        raise RuntimeError("Generation returned empty or non-finite audio")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.output, wav, sample_rate, subtype="PCM_16")
    print(json.dumps({"output": str(args.output), "speaker": speaker, "sample_rate": sample_rate,
                      "seconds": len(wav) / sample_rate}, ensure_ascii=False))


if __name__ == "__main__":
    main()
