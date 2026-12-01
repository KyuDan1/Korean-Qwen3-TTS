# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import argparse
import json
import os
import shutil

import torch
from accelerate import Accelerator
from finetuning.dataset import TTSDataset
from finetuning.data_io import load_records
from huggingface_hub import snapshot_download
from accelerate.utils import set_seed
from pathlib import Path
from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel
from safetensors.torch import save_file
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoConfig

def train():
    target_speaker_embedding = None

    parser = argparse.ArgumentParser()
    parser.add_argument("--init_model_path", type=str, default="Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    parser.add_argument("--output_model_path", type=str, default="output")
    parser.add_argument("--train_jsonl", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--speaker_name", type=str, default="speaker_test")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--attn_implementation", choices=["sdpa", "eager", "flash_attention_2"], default="sdpa")
    parser.add_argument("--mixed_precision", choices=["bf16", "fp16", "no"], default="bf16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_steps", type=int, default=None, help="Optional optimizer-step limit for smoke tests")
    args = parser.parse_args()
    if min(args.batch_size, args.num_epochs, args.gradient_accumulation_steps) < 1 or args.lr <= 0:
        parser.error("Batch size, epochs, accumulation and learning rate must be positive")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max_steps must be positive")
    if not args.speaker_name or args.speaker_name != args.speaker_name.lower() or not all(c.isascii() and (c.isalnum() or c in "_-") for c in args.speaker_name):
        parser.error("Use a lowercase ASCII speaker name with letters, digits, hyphens or underscores")
    output_root = Path(args.output_model_path).resolve()
    if output_root.exists() and any(output_root.iterdir()):
        parser.error("Output directory must be new or empty to avoid overwriting checkpoints")
    train_data = load_records(args.train_jsonl, require_codes=True)
    set_seed(args.seed)

    accelerator = Accelerator(gradient_accumulation_steps=args.gradient_accumulation_steps, mixed_precision=args.mixed_precision)
    if accelerator.num_processes != 1:
        raise ValueError("This recipe supports one process / one device; do not launch distributed training")

    MODEL_PATH = str(Path(args.init_model_path).resolve()) if Path(args.init_model_path).is_dir() else snapshot_download(args.init_model_path)
    if Path(MODEL_PATH).resolve() == output_root or Path(MODEL_PATH).resolve() in output_root.parents:
        raise ValueError("Output must be outside the source model directory")
    with open(os.path.join(MODEL_PATH, "config.json"), encoding="utf-8") as f:
        source_config = json.load(f)
    if source_config.get("tts_model_type") != "base":
        raise ValueError("Initialize from a Qwen3-TTS Base checkpoint with a speaker encoder, not a published CustomVoice fine-tune")
    load_dtype = torch.float32 if args.mixed_precision in ("no", "fp16") else torch.bfloat16
    if args.attn_implementation == "flash_attention_2" and load_dtype == torch.float32:
        raise ValueError("Use bf16 with FlashAttention 2, or use SDPA")

    qwen3tts = Qwen3TTSModel.from_pretrained(
        MODEL_PATH,
        dtype=load_dtype,
        attn_implementation=args.attn_implementation,
    )
    config = AutoConfig.from_pretrained(MODEL_PATH)

    dataset = TTSDataset(train_data, qwen3tts.processor, config)
    train_dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=dataset.collate_fn)

    qwen3tts.model.speaker_encoder.requires_grad_(False)
    optimizer = AdamW((p for p in qwen3tts.model.parameters() if p.requires_grad), lr=args.lr, weight_decay=0.01)

    model, optimizer, train_dataloader = accelerator.prepare(
        qwen3tts.model, optimizer, train_dataloader
    )

    num_epochs = args.num_epochs
    model.train()
    model.speaker_encoder.eval()
    optimizer_steps = 0

    for epoch in range(num_epochs):
        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(model), accelerator.autocast():

                input_ids = batch['input_ids']
                codec_ids = batch['codec_ids']
                ref_mels = batch['ref_mels']
                text_embedding_mask = batch['text_embedding_mask']
                codec_embedding_mask = batch['codec_embedding_mask']
                attention_mask = batch['attention_mask']
                codec_0_labels = batch['codec_0_labels']
                codec_mask = batch['codec_mask']

                with torch.no_grad():
                    speaker_embedding = model.speaker_encoder(ref_mels.to(model.device).to(model.dtype)).detach()
                if target_speaker_embedding is None:
                    target_speaker_embedding = speaker_embedding[:1].detach().clone()

                input_text_ids = input_ids[:, :, 0]
                input_codec_ids = input_ids[:, :, 1]

                input_text_embedding = model.talker.text_projection(
                    model.talker.model.text_embedding(input_text_ids)
                ) * text_embedding_mask
                input_codec_embedding = model.talker.model.codec_embedding(input_codec_ids) * codec_embedding_mask
                input_codec_embedding[:, 6, :] = speaker_embedding

                input_embeddings = input_text_embedding + input_codec_embedding

                for i in range(1, 16):
                    codec_i_embedding = model.talker.code_predictor.get_input_embeddings()[i - 1](codec_ids[:, :, i])
                    codec_i_embedding = codec_i_embedding * codec_mask.unsqueeze(-1)
                    input_embeddings = input_embeddings + codec_i_embedding

                outputs = model.talker(
                    inputs_embeds=input_embeddings[:, :-1, :],
                    attention_mask=attention_mask[:, :-1],
                    # Transformers' causal loss shifts labels internally.
                    labels=codec_0_labels[:, :-1],
                    output_hidden_states=True,
                    use_cache=False,
                )

                hidden_states = outputs.hidden_states[0][-1]
                # Predict residual codebooks from the state BEFORE codec-0,
                # matching the inference code predictor's conditioning.
                talker_hidden_states = hidden_states[codec_mask[:, 1:]]
                talker_codec_ids = codec_ids[codec_mask]

                sub_talker_logits, sub_talker_loss = model.talker.forward_sub_talker_finetune(talker_codec_ids, talker_hidden_states)

                loss = outputs.loss + 0.3 * sub_talker_loss

                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite training loss")
                accelerator.backward(loss)

                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), 1.0)

                optimizer.step()
                optimizer.zero_grad()
                if accelerator.sync_gradients:
                    optimizer_steps += 1

            if step % 10 == 0:
                accelerator.print(f"Epoch {epoch} | Step {step} | Loss: {loss.item():.4f}")

            if args.max_steps is not None and optimizer_steps >= args.max_steps:
                break

        if accelerator.is_main_process:
            output_dir = os.path.join(args.output_model_path, f"checkpoint-epoch-{epoch}")
            # Export tokenizer/config assets only; do not duplicate source weights or caches.
            os.makedirs(output_dir, exist_ok=False)
            for asset in Path(MODEL_PATH).iterdir():
                if asset.name == "speech_tokenizer" and asset.is_dir():
                    shutil.copytree(asset, Path(output_dir) / asset.name, ignore=shutil.ignore_patterns(".cache", ".git"))
                elif asset.is_file() and (asset.suffix in (".json", ".txt", ".model") or asset.name == "LICENSE") and not asset.name.endswith(".index.json"):
                    shutil.copy2(asset, output_dir)

            input_config_file = os.path.join(MODEL_PATH, "config.json")
            output_config_file = os.path.join(output_dir, "config.json")
            with open(input_config_file, 'r', encoding='utf-8') as f:
                config_dict = json.load(f)
            config_dict["tts_model_type"] = "custom_voice"
            talker_config = config_dict.get("talker_config", {})
            talker_config["spk_id"] = {
                args.speaker_name: 3000
            }
            talker_config["spk_is_dialect"] = {
                args.speaker_name: False
            }
            config_dict["talker_config"] = talker_config

            with open(output_config_file, 'w', encoding='utf-8') as f:
                json.dump(config_dict, f, indent=2, ensure_ascii=False)

            unwrapped_model = accelerator.unwrap_model(model)
            state_dict = {k: v.detach().to("cpu") for k, v in unwrapped_model.state_dict().items()}

            drop_prefix = "speaker_encoder"
            keys_to_drop = [k for k in state_dict.keys() if k.startswith(drop_prefix)]
            for k in keys_to_drop:
                del state_dict[k]

            state_dict['talker.model.codec_embedding.weight'] = state_dict['talker.model.codec_embedding.weight'].clone()
            weight = state_dict['talker.model.codec_embedding.weight']
            state_dict['talker.model.codec_embedding.weight'][3000] = target_speaker_embedding[0].detach().to(weight.device).to(weight.dtype)
            save_path = os.path.join(output_dir, "model.safetensors")
            save_file(state_dict, save_path)
            with open(os.path.join(output_dir, "training_args.json"), "w", encoding="utf-8") as f:
                json.dump({**vars(args), "epoch": epoch, "optimizer_steps": optimizer_steps}, f, indent=2)
            accelerator.print(f"Saved {output_dir}")
        if args.max_steps is not None and optimizer_steps >= args.max_steps:
            break

if __name__ == "__main__":
    train()
