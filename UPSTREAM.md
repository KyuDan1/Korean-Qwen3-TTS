# Upstream attribution

The `qwen_tts/` runtime and the original fine-tuning implementation are from
[QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS), commit
`022e286b98fbec7e1e916cb940cdf532cd9f488e`, under Apache-2.0.
Copyright notices and LICENSE are retained. Trailing whitespace was normalized.

This repository adds Korean checkpoint discovery, an inference CLI, input
validation, configurable training, checkpoint export, and documentation.
Training changes include text projection, single causal-label shifting,
previous-frame conditioning for residual codebooks, frozen speaker encoder,
and single-process enforcement.
The upstream dataset uses automatic language conditioning during training;
Korean inference explicitly selects `Korean`.
The published checkpoints were fine-tuned on an in-house dataset.
The included training recipe is adapted from upstream and is not an archived
record of the exact historical runs that produced the published weights.
