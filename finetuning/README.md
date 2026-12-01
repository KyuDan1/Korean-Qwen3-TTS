# 한국어 단일 화자 파인튜닝

Qwen의 공개 SFT 코드를 기반으로 전처리·학습·체크포인트 저장 경로를 정리한 레시피입니다.
배포된 모델의 원래 학습 실행을 그대로 복구한 코드는 아닙니다. [변경 사항](../UPSTREAM.md)
모든 명령은 저장소 루트에서 실행하세요.

## 1. 데이터

한 화자만 포함하는 mono 24 kHz WAV와 대응되는 한국어 전사를 준비합니다.
참조 음성은 모든 샘플에 동일한 파일을 사용합니다.

```jsonl
{"audio":"../data/utt0001.wav","text":"안녕하세요. 오늘도 좋은 하루 보내세요.","ref_audio":"../data/reference.wav"}
{"audio":"../data/utt0002.wav","text":"이 문장은 한국어 음성 학습을 위한 예시입니다.","ref_audio":"../data/reference.wav"}
```

상대 경로는 **JSONL 파일이 있는 폴더 기준**입니다. [예제](../examples/train_raw.jsonl)를 참고하세요.
공백 전사, 누락 파일, 서로 다른 참조 음성은 검사 단계에서 거부합니다.
전처리는 mono 24 kHz인지 검사하며 자동 리샘플링하지 않습니다.
필요하면 별도 파일로 변환합니다.

```bash
ffmpeg -i original.wav -ac 1 -ar 24000 data/utt0001.wav
```

## 2. 오디오 코드 추출

```bash
python -m finetuning.prepare_data \
  --input_jsonl examples/train_raw.jsonl \
  --output_jsonl data/train_with_codes.jsonl \
  --tokenizer_model_path Qwen/Qwen3-TTS-Tokenizer-12Hz \
  --device cuda:0 --batch_size 4
```

로컬 토크나이저 폴더도 사용할 수 있습니다. 출력 파일에는 절대 경로와 `[frames, 16]` 형태의
`audio_codes`가 추가됩니다. 출력이 이미 있으면 덮어쓰지 않습니다.
실행이 중단되면 출력이 일부만 기록됐을 수 있으므로 새 출력 파일로 다시 실행하세요.

## 3. 학습

```bash
python -m finetuning.sft_12hz \
  --init_model_path Qwen/Qwen3-TTS-12Hz-1.7B-Base \
  --train_jsonl data/train_with_codes.jsonl \
  --output_model_path checkpoints/my_voice \
  --speaker_name my_voice \
  --batch_size 1 --gradient_accumulation_steps 4 \
  --lr 2e-5 --num_epochs 3 \
  --mixed_precision bf16 --attn_implementation sdpa --seed 42
```

- Base 체크포인트의 Hub ID와 로컬 디렉터리를 모두 지원합니다.
- 단일 프로세스 / 단일 장치 학습입니다. 여러 GPU 분산 학습으로 실행하면 명확한 오류를 냅니다.
- 기본은 BF16 + SDPA입니다. FlashAttention은 설치 후 `--attn_implementation flash_attention_2`로 선택할 수 있습니다.
- 학습은 전체 talker 파라미터를 업데이트하며 speaker encoder는 고정합니다. LoRA 학습이 아닙니다.
- 전체 파인튜닝은 추론보다 훨씬 많은 메모리가 필요합니다. 시퀀스 길이와 배치 크기에 따라 달라지며 12GB GPU에서 전체 1.7B 학습은 검증하지 않았습니다.
- `--max_steps 1`로 한 번의 optimizer step만 실행하는 연동 검사를 할 수 있습니다.
- 출력 디렉터리가 비어 있지 않으면 덮어쓰지 않습니다. optimizer/scheduler 상태를 보관하는 중단 후 재개 기능은 제공하지 않습니다.
- upstream과 같은 Auto 언어 조건의 데이터 배치를 사용합니다. 추론에서는 `Korean`을 명시합니다.

스피커 이름은 소문자 ASCII 영문·숫자·`_`·`-`로 지정합니다.
같은 참조 음성에서 얻은 embedding을 내보낸 체크포인트의 speaker token 3000에 저장합니다.
text projection, causal loss의 한 번만 적용되는 label shift, residual codebook의 이전 프레임 조건을
추론 경로와 맞췄습니다.

## 4. 저장된 모델 실행

각 epoch가 끝나면 `checkpoint-epoch-0`, `checkpoint-epoch-1`, …을 저장합니다.
출력에 `model.safetensors`, CustomVoice config, 텍스트/음성 토크나이저 및 `training_args.json`이 포함됩니다.

```bash
python inference.py \
  --model checkpoints/my_voice/checkpoint-epoch-2 \
  --text "안녕하세요. 새롭게 학습한 목소리입니다." \
  --output outputs/my_voice.wav
```

저장된 체크포인트는 `generate_custom_voice`로 사용할 수 있으며 참조 음성을 추가 입력하지 않습니다.
공개하려면 학습 데이터의 로컬 경로 등이 들어 있는 `training_args.json` 내용을 먼저 확인하세요.

## 검증 범위

데이터 검사 단위 테스트와 작은 Qwen 구조 모델의 전처리 → 학습 → 체크포인트 저장 연동 검사를 제공합니다.
전체 1.7B 모델의 완전한 재학습 및 수렴 품질은 이번 배포 검증 범위에 포함하지 않습니다.

검사를 직접 실행하려면:

```bash
python -m unittest discover -s tests -v
python tests/smoke_training.py --base-model Qwen/Qwen3-TTS-12Hz-1.7B-Base
```

두 번째 명령은 원본 1.7B 가중치 대신 작은 무작위 초기화 모델을 만들고,
실제 음성 토크나이저·synthetic 테스트 오디오로 학습/저장/재로딩을 검사합니다.
최초 실행 시 토크나이저 등의 파일이 다운로드됩니다. `--base-model`에 로컬 Base 폴더도 지정할 수 있습니다.
