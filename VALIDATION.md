# Release validation

Environment: Python 3.10, PyTorch 2.11.0+cu128, Transformers 4.57.3,
Accelerate 1.12.0, SoundFile 0.14.0 and safetensors 0.8.0.
Checks use CPU to avoid interrupting existing GPU services.

## Code and training

- Python compilation and the workflow unit tests passed.
- Building the runtime wheel with `pip wheel --no-deps --no-build-isolation .` passed.
- A real local Minji checkpoint generated a 1.12-second, 24 kHz WAV from `안녕하세요.`
  using CPU BF16 and SDPA.
- `tests/smoke_training.py` passed the complete preprocessing → optimizer update →
  CustomVoice export → reload → WAV generation pipeline using a tiny Qwen architecture
  with real speech-tokenizer weights and a synthetic waveform.
- The integration test verifies that text-projection weights change, the exported
  speaker token is populated, and the speaker encoder is omitted from CustomVoice weights.

The tiny training test validates execution and export, not full-size 1.7B training
convergence or historical training reproducibility. CPU execution is slower than CUDA.
SoX and FlashAttention were not installed; neither was required for these checks.

## Checkpoint verification

All 16 checkpoints were uploaded publicly and their weights verified.
`release_manifest.json` records Hub revisions, byte sizes and SHA-256 hashes for the
model and speech-tokenizer weights. Configuration and tokenizer files were additionally
verified against their remote Git blob hashes. All 16 models passed the short inference smoke check; per-model results are recorded
in the release manifest. Minji was downloaded anonymously from the public Hub and
loaded using its Hugging Face repository ID. The other 15 tests used local weights
whose hashes matched the uploaded checkpoints.

Short generation smoke checks verify loading, speaker selection, decoder execution,
finite nonempty audio and the 24 kHz output rate. The 8-token cap intentionally limits
these tests to short audio fragments; it is not a pronunciation or audio-quality evaluation.

## Per-model inference results

| Speaker | Load source | WAV sample rate | Generated seconds | Result |
| --- | --- | --- | --- | --- |
| `minjoon` | local | 24000 Hz | 0.56 | PASS |
| `byungchul` | local | 24000 Hz | 0.56 | PASS |
| `dohyun` | local | 24000 Hz | 0.56 | PASS |
| `hajun` | local | 24000 Hz | 0.56 | PASS |
| `hayoon` | local | 24000 Hz | 0.56 | PASS |
| `jian` | local | 24000 Hz | 0.56 | PASS |
| `jungwoo` | local | 24000 Hz | 0.56 | PASS |
| `junseo` | local | 24000 Hz | 0.56 | PASS |
| `mansu` | local | 24000 Hz | 0.56 | PASS |
| `minji` | huggingface | 24000 Hz | 0.56 | PASS |
| `seoa` | local | 24000 Hz | 0.56 | PASS |
| `seoyeon` | local | 24000 Hz | 0.56 | PASS |
| `siwoo` | local | 24000 Hz | 0.56 | PASS |
| `sunja` | local | 24000 Hz | 0.56 | PASS |
| `youngsoon` | local | 24000 Hz | 0.56 | PASS |
| `seungyeon` | local | 24000 Hz | 0.56 | PASS |

## Listening gallery

The GitHub Pages gallery includes 16 full-length Korean voice previews (rather than
the short smoke-test fragments) and six numeric examples. Three numeric examples use
the original Minjoon samples; three were generated from the released Minji checkpoint
with the displayed original text, including the literal `%` symbol.
See `docs/sample-manifest.json` for text, voice, duration and audio hashes.

Browser checks passed for all 22 WAV URLs, actual playback, voice switching/pausing,
search, category filters, number-demo speaker tabs, and 1440px / 390px layouts.
The page uses a locally bundled Pretendard font with its OFL license.
