# Korean Qwen3-TTS

Qwen3-TTS 기반 한국어 단일 화자 TTS 파인튜닝 모델 **16개**와 추론·학습 코드입니다.
모델 소유자가 설명한 학습 데이터는 **in-house dataset**이며 데이터 자체는 배포하지 않습니다.
가중치는 Hugging Face에, 실행 코드와 학습 예제는 이 GitHub 저장소에 있습니다.

- **모델:** Qwen3-TTS 12Hz / 1.7B / `custom_voice`
- **출력:** 24 kHz WAV
- **추론:** 텍스트와 모델만 필요합니다. 화자는 체크포인트 설정에서 자동으로 선택합니다.
- **코드:** 검증에 사용한 Qwen 런타임 소스를 포함합니다. [원본 및 변경 사항](UPSTREAM.md)

## 목소리 미리 듣기

**[GitHub Pages 데모 열기](https://kyudan1.github.io/Korean-Qwen3-TTS/)**

민준을 포함한 16개 목소리의 전체 샘플을 재생하고 WAV로 다운로드할 수 있습니다.
이름 검색과 내레이션·아나운서·아동·방언 필터를 제공합니다.

### 숫자와 단위까지, 문장 속에서

날짜·시간·금액, 소수·온도·거리, 퍼센트·디지털 단위가 포함된 문장을 음성으로 변환합니다.
**한국어 숫자와 단위를 자연스럽게 읽는 활용 사례**를
[숫자·단위 데모](https://kyudan1.github.io/Korean-Qwen3-TTS/#numbers)에서 확인할 수 있습니다.

- **날짜·금액:** `2026년 8월 13일`, `오후 3시 30분`, `12만 4,500원`
- **퍼센트·단위:** `85%`, `2.4기가바이트`, `초당 120메가비트`
- **소수·측정값:** `27.5도`, `3.2킬로미터`, `750그램`

민준의 기존 예시 3개와 공개 민지 체크포인트로 새로 생성한 예시 3개를 제공합니다.
민준 예시의 입력은 `85퍼센트`, 민지 예시의 입력은 `85%`이며 페이지에 실제 입력을 표시합니다.
이는 문장별 생성 예시이며 모든 화자·문장에 대한 정확도 보장을 의미하지 않습니다.

한국어에 맞춘 다양한 화자, 참조 음성 없이 쓰는 단일 화자 추론,
24 kHz WAV 출력, 공개 가중치와 학습 코드도 이 프로젝트의 특징입니다.

## 설치

Python 3.10 이상(3.10에서 검증), PyTorch를 지원하는 환경이 필요합니다.
CUDA GPU를 권장하며 CPU에서도 실행할 수 있지만 느립니다.
GPU 사용 시 먼저 환경에 맞는 [PyTorch](https://pytorch.org/get-started/locally/)를 설치하세요.

```bash
git clone https://github.com/KyuDan1/Korean-Qwen3-TTS.git
cd Korean-Qwen3-TTS
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

`transformers==4.57.3`, `accelerate==1.12.0`을 사용합니다. FlashAttention은 필수가 아닙니다.
SoX 경고가 나타나면 OS 패키지 관리자로 설치할 수 있습니다(예: Ubuntu `sudo apt install sox`).
아래 WAV 생성 경로는 SoX 없이도 검증했습니다.

## 빠른 추론

```bash
python inference.py \
  --model Kyudan/Qwen3-TTS-12Hz-1.7B-Korean-minji \
  --text "안녕하세요. 한국어 음성 합성 모델입니다." \
  --output outputs/minji.wav
```

기본값은 CUDA가 있으면 GPU, 없으면 CPU를 사용합니다. 처음 실행할 때 모델 약 4.5GB를 다운로드합니다.
GPU 메모리가 부족하면 실행 중인 작업을 확인하거나 `--device cpu --dtype bfloat16`을 사용하세요.
CPU 기본 dtype은 float32이며, bfloat16 지원과 속도는 CPU·PyTorch 환경에 따라 다릅니다.

```bash
# UTF-8 파일 입력
python inference.py --model Kyudan/Qwen3-TTS-12Hz-1.7B-Korean-dohyun \
  --text-file input.txt --output outputs/dohyun.wav

# 로컬 체크포인트
python inference.py --model /path/to/checkpoint --text "반갑습니다." --device cuda:0

# 모델 목록 / 모든 옵션
python inference.py --list-models
python inference.py --help
```

`--speaker`는 생략하면 자동 선택됩니다. 직접 지정한다면 아래 표의 정확한 이름을 사용하세요.
`--instruct`로 스타일 지시를 전달할 수 있지만, 이 파인튜닝 모델의 지시 수행 품질은 별도 평가하지 않았습니다.
`--max-new-tokens`는 기본 2048이며 제한에 도달하면 오디오가 잘릴 수 있습니다.
긴 문단은 문장 단위로 나누어 생성하는 것을 권장합니다.

## Python API

```python
import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel

model = Qwen3TTSModel.from_pretrained(
    "Kyudan/Qwen3-TTS-12Hz-1.7B-Korean-minji",
    device_map="cuda:0",
    dtype=torch.bfloat16,
    attn_implementation="sdpa",
)
wavs, sample_rate = model.generate_custom_voice(
    text="안녕하세요. 한국어 음성 합성 모델입니다.",
    language="Korean",
    speaker="minji",
    non_streaming_mode=True,
    max_new_tokens=2048,
)
sf.write("minji.wav", wavs[0], sample_rate)
```

## 모델 목록

[Hugging Face 컬렉션에서 16개 모델 보기](https://huggingface.co/collections/Kyudan/korean-qwen3-tts-6b0ed35b5a8a8adb03f92e0a)

모든 모델에 가중치, 설정, 텍스트 토크나이저, `speech_tokenizer/`가 포함됩니다.
모델별 정확한 ID는 [models.json](models.json)에서도 확인할 수 있습니다.

| Speaker | Hugging Face |
| --- | --- |
| `minjoon` (민준) | [Kyudan/Qwen3-TTS-12Hz-1.7B-Korean-minjoon](https://huggingface.co/Kyudan/Qwen3-TTS-12Hz-1.7B-Korean-minjoon) |
| `byungchul` | [Kyudan/Qwen3-TTS-12Hz-1.7B-Korean-byungchul](https://huggingface.co/Kyudan/Qwen3-TTS-12Hz-1.7B-Korean-byungchul) |
| `dohyun` | [Kyudan/Qwen3-TTS-12Hz-1.7B-Korean-dohyun](https://huggingface.co/Kyudan/Qwen3-TTS-12Hz-1.7B-Korean-dohyun) |
| `hajun` | [Kyudan/Qwen3-TTS-12Hz-1.7B-Korean-hajun](https://huggingface.co/Kyudan/Qwen3-TTS-12Hz-1.7B-Korean-hajun) |
| `hayoon` | [Kyudan/Qwen3-TTS-12Hz-1.7B-Korean-hayoon](https://huggingface.co/Kyudan/Qwen3-TTS-12Hz-1.7B-Korean-hayoon) |
| `jian` | [Kyudan/Qwen3-TTS-12Hz-1.7B-Korean-jian](https://huggingface.co/Kyudan/Qwen3-TTS-12Hz-1.7B-Korean-jian) |
| `jungwoo` | [Kyudan/Qwen3-TTS-12Hz-1.7B-Korean-jungwoo](https://huggingface.co/Kyudan/Qwen3-TTS-12Hz-1.7B-Korean-jungwoo) |
| `junseo` | [Kyudan/Qwen3-TTS-12Hz-1.7B-Korean-junseo](https://huggingface.co/Kyudan/Qwen3-TTS-12Hz-1.7B-Korean-junseo) |
| `mansu` | [Kyudan/Qwen3-TTS-12Hz-1.7B-Korean-mansu](https://huggingface.co/Kyudan/Qwen3-TTS-12Hz-1.7B-Korean-mansu) |
| `minji` | [Kyudan/Qwen3-TTS-12Hz-1.7B-Korean-minji](https://huggingface.co/Kyudan/Qwen3-TTS-12Hz-1.7B-Korean-minji) |
| `seoa` | [Kyudan/Qwen3-TTS-12Hz-1.7B-Korean-seoa](https://huggingface.co/Kyudan/Qwen3-TTS-12Hz-1.7B-Korean-seoa) |
| `seoyeon` | [Kyudan/Qwen3-TTS-12Hz-1.7B-Korean-seoyeon](https://huggingface.co/Kyudan/Qwen3-TTS-12Hz-1.7B-Korean-seoyeon) |
| `siwoo` | [Kyudan/Qwen3-TTS-12Hz-1.7B-Korean-siwoo](https://huggingface.co/Kyudan/Qwen3-TTS-12Hz-1.7B-Korean-siwoo) |
| `sunja` | [Kyudan/Qwen3-TTS-12Hz-1.7B-Korean-sunja](https://huggingface.co/Kyudan/Qwen3-TTS-12Hz-1.7B-Korean-sunja) |
| `youngsoon` | [Kyudan/Qwen3-TTS-12Hz-1.7B-Korean-youngsoon](https://huggingface.co/Kyudan/Qwen3-TTS-12Hz-1.7B-Korean-youngsoon) |
| `seungyeon` | [Kyudan/Qwen3-TTS-12Hz-1.7B-Korean-seungyeon](https://huggingface.co/Kyudan/Qwen3-TTS-12Hz-1.7B-Korean-seungyeon) |

로컬에 실제 가중치가 있는 16개만 배포합니다. 폴더명과 UI 표시 이름이 다를 수 있으므로
추론에는 각 `config.json`에 기록된 speaker 이름을 사용합니다.

## 한국어 단일 화자 파인튜닝

[학습 가이드](finetuning/README.md)에 데이터 형식, 전처리, 학습 및 저장 모델 추론을 설명했습니다.

```bash
python -m finetuning.prepare_data \
  --input_jsonl examples/train_raw.jsonl \
  --output_jsonl data/train_with_codes.jsonl \
  --device cuda:0

python -m finetuning.sft_12hz \
  --init_model_path Qwen/Qwen3-TTS-12Hz-1.7B-Base \
  --train_jsonl data/train_with_codes.jsonl \
  --output_model_path checkpoints/my_voice \
  --speaker_name my_voice --batch_size 1 --num_epochs 3
```

예제 JSONL의 WAV 경로를 본인 데이터로 바꿔야 합니다. 예제 오디오는 포함하지 않습니다.
학습 시작점은 speaker encoder가 있는 **Base** 모델입니다.
배포된 `custom_voice` 체크포인트를 이 학습 스크립트의 초기 모델로 사용할 수는 없습니다.
학습 예제의 하이퍼파라미터는 실행 예시이며, 공개 모델의 과거 학습 설정을 의미하지 않습니다.

## 학습 데이터와 평가 범위

- 모델 소유자의 데이터 설명: **in-house dataset**. 학습 음성·전사 데이터는 공개하지 않습니다.
- 기반 모델 계열: Qwen3-TTS. 제공 학습 레시피는 `Qwen/Qwen3-TTS-12Hz-1.7B-Base`를 사용합니다.
- 원래 학습 실행 로그 및 전체 데이터 계보는 검증하지 않았습니다. 정확한 재학습 재현을 보장하지 않습니다.
- 한국어 음성 생성용 모델입니다. 다른 언어, 음성 복제, 장문 안정성 및 스타일 제어 성능은 평가하지 않았습니다.
- 음성 생성 시 발음 오류, 반복, 잡음이 발생할 수 있습니다. 정량적인 음질·인식률 벤치마크는 제공하지 않습니다.
- 실행 검증 결과는 [VALIDATION.md](VALIDATION.md)에 기록합니다.

## 라이선스

**자체 코드와 한국어 파인튜닝 모델은 비상업적 용도로만 사용할 수 있습니다.**

- Kyudan Jung (KAIST AI)의 자체 코드·문서·수정분: [PolyForm Noncommercial 1.0.0](LICENSE).
- 한국어 파인튜닝 모델의 자체 기여분: [CC BY-NC 4.0](MODEL_LICENSE.md).
- 원본 Qwen 코드와 모델 구성요소: 기존 라이선스를 유지합니다. [원본 및 변경 사항](UPSTREAM.md), [Apache-2.0](LICENSES/Apache-2.0.txt).
- 기존에 Apache-2.0 등으로 배포된 사본에 이미 부여된 권한은 소급 취소되지 않습니다.
- 비공개 학습 데이터나 제3자 음성·상표에 대한 권한을 부여하지 않습니다.

Original project contributions are licensed under PolyForm Noncommercial 1.0.0;
Korean fine-tuned model contributions are CC BY-NC 4.0. Commercial use of these
contributions is not permitted under these licenses. Upstream licenses and rights
already granted for earlier copies remain unchanged.

## English

This repository provides inference and an adapted single-speaker fine-tuning recipe for
16 Korean Qwen3-TTS 12Hz 1.7B checkpoints. The owner describes the training data as an
**in-house dataset**; training data is not distributed. Download weights from the model
links above, install this repository, and run `inference.py`. Each checkpoint is a full
CustomVoice model with its speech tokenizer included. Use `generate_custom_voice`,
`language="Korean"`, and the checkpoint's exact speaker name. The training recipe uses
a Base model and is not an archived reproduction of the original training runs.
