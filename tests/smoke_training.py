"""Exercise preprocessing, one training update, export and inference on a tiny model.

Run from the repository root. This tests the pipeline, not training convergence.
The base model's tokenizer is downloaded (~650 MiB); its 1.7B weights are not.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

from qwen_tts.core.models.configuration_qwen3_tts import Qwen3TTSConfig
from qwen_tts.core.models.modeling_qwen3_tts import Qwen3TTSForConditionalGeneration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default="Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    args = parser.parse_args()
    source = Path(args.base_model)
    if not source.is_dir():
        source = Path(snapshot_download(args.base_model, allow_patterns=[
            "config.json", "generation_config.json", "preprocessor_config.json",
            "tokenizer_config.json", "vocab.json", "merges.txt", "speech_tokenizer/*",
        ]))
    env = {**os.environ, "ACCELERATE_USE_CPU": "true", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
    repo = Path(__file__).resolve().parents[1]

    def run(*args):
        subprocess.run([sys.executable, *map(str, args)], cwd=repo, env=env, check=True, timeout=300)

    with tempfile.TemporaryDirectory(prefix="qwen-training-smoke-") as temp:
        root = Path(temp)
        base = root / "base"
        base.mkdir()
        config = json.loads((source / "config.json").read_text())
        if config["tts_model_type"] != "base":
            raise ValueError("Use a Qwen3-TTS Base checkpoint")
        talker = config["talker_config"]
        talker.update(hidden_size=64, text_hidden_size=64, intermediate_size=128,
                      num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                      head_dim=32, max_position_embeddings=1024,
                      rope_scaling={"interleaved": True, "mrope_section": [6, 5, 5],
                                    "rope_type": "default", "type": "default"})
        talker["code_predictor_config"].update(
            hidden_size=64, intermediate_size=128, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=1, head_dim=32,
            max_position_embeddings=128, layer_types=["full_attention"],
        )
        config["speaker_encoder_config"].update(
            enc_dim=64, enc_channels=[32, 32, 32, 32, 96],
            enc_attention_channels=16, enc_se_channels=16,
        )
        torch.manual_seed(42)
        model = Qwen3TTSForConditionalGeneration(Qwen3TTSConfig(**config))
        save_file(model.state_dict(), base / "model.safetensors")
        del model
        (base / "config.json").write_text(json.dumps(config))
        for name in ("generation_config.json", "preprocessor_config.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
            shutil.copy2(source / name, base / name)
        shutil.copytree(source / "speech_tokenizer", base / "speech_tokenizer",
                        ignore=shutil.ignore_patterns(".cache"))
        wav = (0.1 * np.sin(2 * np.pi * 220 * np.arange(24000) / 24000)).astype(np.float32)
        sf.write(root / "sample.wav", wav, 24000)
        (root / "raw.jsonl").write_text(json.dumps({
            "audio": "sample.wav", "ref_audio": "sample.wav", "text": "안녕하세요.",
        }, ensure_ascii=False) + "\n", encoding="utf-8")
        run("-m", "finetuning.prepare_data", "--input_jsonl", root / "raw.jsonl",
            "--output_jsonl", root / "codes.jsonl", "--tokenizer_model_path", base / "speech_tokenizer",
            "--device", "cpu", "--batch_size", "1")
        run("-m", "finetuning.sft_12hz", "--init_model_path", base,
            "--train_jsonl", root / "codes.jsonl", "--output_model_path", root / "trained",
            "--speaker_name", "smoke_test", "--batch_size", "1", "--gradient_accumulation_steps", "1",
            "--num_epochs", "1", "--max_steps", "1", "--mixed_precision", "no")
        checkpoint = root / "trained/checkpoint-epoch-0"
        saved = json.loads((checkpoint / "config.json").read_text())
        assert saved["tts_model_type"] == "custom_voice"
        assert saved["talker_config"]["spk_id"] == {"smoke_test": 3000}
        with safe_open(base / "model.safetensors", framework="pt") as before, safe_open(checkpoint / "model.safetensors", framework="pt") as after:
            assert not any(k.startswith("speaker_encoder") for k in after.keys())
            projection = next(k for k in after.keys() if k.startswith("talker.text_projection") and k.endswith("weight"))
            assert not torch.equal(before.get_tensor(projection), after.get_tensor(projection)), "Text projection was not trained"
            assert not torch.equal(before.get_tensor("talker.model.codec_embedding.weight")[3000],
                                   after.get_tensor("talker.model.codec_embedding.weight")[3000])
        run("inference.py", "--model", checkpoint, "--device", "cpu", "--dtype", "float32",
            "--text", "안녕하세요.", "--max-new-tokens", "4", "--output", root / "generated.wav")
        generated, sr = sf.read(root / "generated.wav")
        assert sr == 24000 and generated.size > 0 and np.isfinite(generated).all()
        print("PASS: preprocessing, optimizer update, CustomVoice export and reload/inference")


if __name__ == "__main__":
    main()
