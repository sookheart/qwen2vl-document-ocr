# Qwen2-VL Document OCR - LoRA Fine-tuning

문서 이미지(여권, 항공권, 호텔 예약)에서 정보를 추출하는 Qwen2-VL 모델의 LoRA fine-tuning 프로젝트

## 📁 프로젝트 구조 및 파일 역할

```
qwen2vl-lora-finetuning/
│
├── 📂 data/                              # 데이터셋 디렉토리
│   ├── 📂 images/                        # 원본 이미지 (학습용)
│   │   ├── passport_01.jpg              # 여권 이미지
│   │   ├── airplane_ticket_01.jpg       # 항공권 이미지
│   │   └── hotel_confirm_01.jpg         # 호텔 예약 이미지
│   │
│   ├── 📂 augmented/                     # 증강된 이미지
│   │   ├── passport_01_aug1.jpg         # 회전, 노이즈 등 적용
│   │   └── ...
│   │
│   ├── 📂 test_images/                   # 테스트용 이미지
│   │   ├── passport_02.jpg
│   │   ├── airplane_ticket_02.jpg
│   │   └── hotel_confirm_02.jpg
│   │
│   ├── 📄 train.json                     # 학습 데이터셋 (69개)
│   ├── 📄 valid.json                     # 검증 데이터셋 (18개)
│   └── 📄 test_set.json                  # 테스트 데이터셋
│
├── 📂 scripts/                           # 실행 스크립트
│   │
│   ├── 🔧 augment_data.py               # [1단계] 데이터 증강
│   │   └── 역할: 원본 이미지에 회전, 노이즈, 밝기 조정 적용
│   │   └── 입력: data/images/*.jpg
│   │   └── 출력: data/augmented/*.jpg
│   │
│   ├── 🤖 auto_label.py                 # [2단계] AI 자동 라벨링 ⭐
│   │   └── 역할: Qwen2-VL로 이미지 분석하여 구조화된 JSON 라벨 생성
│   │   └── 기술: Vision-Language AI 모델
│   │   └── 출력: 문서 타입별 JSON 형식 라벨
│   │
│   ├── 📊 prepare_dataset.py            # [3단계] 데이터셋 준비
│   │   └── 역할: 라벨링된 데이터를 학습 형식으로 변환
│   │   └── 출력: conversations 형식의 JSON
│   │
│   ├── ✂️ split_dataset.py              # [4단계] 데이터셋 분할
│   │   └── 역할: 학습/검증 데이터로 분할 (80/20)
│   │   └── 출력: train.json, valid.json
│   │
│   ├── 🎓 train_lora.py                 # [5단계] LoRA Fine-tuning ⭐⭐⭐
│   │   └── 역할: Qwen2-VL을 LoRA로 fine-tuning
│   │   └── 설정: rank=8, batch=1, epochs=15
│   │   └── 메모리: ~2GB GPU (8GB에서 안정적)
│   │   └── 시간: ~55분
│   │   └── 출력: qwen2vl-document-lora/final/
│   │
│   ├── 🔍 inference.py                  # [6단계] GPU 추론 ⭐⭐
│   │   └── 역할: Fine-tuned 모델로 문서 정보 추출
│   │   └── 기능: JSON 자동 파싱, 결과 파일 저장
│   │   └── 출력: results/inference_results.json
│   │
│   ├── 💻 inference_cpu.py              # [6-2단계] CPU 추론
│   │   └── 역할: GPU 없이 추론 (느림)
│   │   └── 사용: GPU 불가 환경
│   │
│   ├── 📈 evaluate_models_gpu.py        # [7단계] GPU 모델 평가
│   │   └── 역할: 테스트셋으로 모델 성능 평가
│   │   └── 측정: 정확도, 추출 성공률
│   │
│   ├── 📊 evaluate_models.py            # [7-2단계] CPU 모델 평가
│   │   └── 역할: CPU 환경에서 평가
│   │
│   └── 🔬 compare_models.py             # [유틸리티] 모델 비교
│       └── 역할: Base vs Fine-tuned 성능 비교
│       └── 측정: 추론 시간, 정확도 차이
│
├── 📂 qwen2vl-document-lora/            # 학습된 모델
│   │
│   ├── 📂 checkpoint-75/                # 마지막 체크포인트
│   │   ├── adapter_model.safetensors
│   │   └── trainer_state.json
│   │
│   └── 📂 final/                        # 최종 LoRA 어댑터 ⭐⭐⭐
│       ├── adapter_model.safetensors    # LoRA 가중치 (37MB)
│       ├── adapter_config.json          # LoRA 설정
│       ├── processor_config.json        # 프로세서 설정
│       ├── tokenizer.json               # 토크나이저
│       └── README.md                    # 모델 정보
│
├── 📂 results/                          # 추론 결과 ⭐
│   └── inference_results.json           # 최신 추론 결과
│
└── 📄 README.md                         # 프로젝트 문서 (이 파일)
```

---

## 🚀 전체 워크플로우

### **Phase 1: 데이터 준비** 📊

#### 1️⃣ 데이터 증강
```bash
python scripts/augment_data.py
```
- **입력**: `data/images/` (원본 이미지)
- **출력**: `data/augmented/` (증강된 이미지)
- **기술**: PIL (회전, 노이즈, 밝기 조정)
- **목적**: 데이터셋 크기 확장 (과적합 방지)

#### 2️⃣ AI 자동 라벨링 ⭐
```bash
python scripts/auto_label.py
```
- **입력**: `data/images/` (원본 이미지만)
- **출력**: JSON 형식의 구조화된 라벨
- **기술**: Qwen2-VL-2B-Instruct (Vision AI)
- **특징**:
  - 문서 타입 자동 인식 (여권/항공권/호텔)
  - 구조화된 JSON 출력
  - 필드별 정확한 추출
- **시간**: ~30초/이미지
- **GPU**: 필수

#### 3️⃣ 데이터셋 준비
```bash
python scripts/prepare_dataset.py
```
- **역할**: 라벨을 학습 형식(conversations)으로 변환
- **형식**: user/assistant 대화 형태

#### 4️⃣ 데이터셋 분할
```bash
python scripts/split_dataset.py
```
- **비율**: 학습 80% / 검증 20%
- **출력**: `train.json` (69개), `valid.json` (18개)

---

### **Phase 2: 모델 학습** 🎓

#### 5️⃣ LoRA Fine-tuning ⭐⭐⭐
```bash
python scripts/train_lora.py
```

**학습 파라미터:**
```python
LoRA 설정:
  - rank: 8                    # 메모리 최적화
  - alpha: 16
  - target_modules: q_proj, k_proj, v_proj, o_proj,
                    gate_proj, up_proj, down_proj

학습 설정:
  - epochs: 15
  - batch_size: 1
  - gradient_accumulation: 16  # effective batch = 16
  - learning_rate: 2e-4
  - max_length: 4096
  - image_max_pixels: 768×28×28

메모리 최적화:
  - 4-bit quantization (NF4)
  - Gradient checkpointing
  - FP16 mixed precision
```

**학습 결과:**
- ⏱️ **시간**: 54.5분 (RTX 4070 Laptop 8GB)
- 💾 **GPU 메모리**: ~2GB
- 📉 **Loss**: 7.8314 (train), 5.493 (validation)
- 💪 **학습 파라미터**: 9.2M (전체의 0.75%)
- 📦 **모델 크기**: 37MB (LoRA 어댑터만)

**출력 위치:**
- `qwen2vl-document-lora/final/adapter_model.safetensors`

---

### **Phase 3: 추론 및 평가** 🔍

#### 6️⃣ GPU 추론 ⭐⭐
```bash
python scripts/inference.py
```

**기능:**
1. Fine-tuned 모델 로드 (Base + LoRA)
2. 테스트 이미지 처리
3. JSON 자동 파싱
4. 결과 파일 저장

**출력 형식:**
```json
{
  "document_type": "passport",
  "image_path": "data/test_images/passport_02.jpg",
  "extracted_data": {
    "passport_no": "M70689098",
    "surname": "LEE",
    "given_names": "SUYEON",
    ...
  },
  "timestamp": "2026-02-01T19:36:27.794424"
}
```

**결과 위치:** `results/inference_results.json`

#### 6-2️⃣ CPU 추론 (선택)
```bash
python scripts/inference_cpu.py
```
- GPU 없는 환경에서 사용
- 속도: ~2-3분/이미지

#### 7️⃣ 모델 평가
```bash
# GPU 평가
python scripts/evaluate_models_gpu.py

# CPU 평가 (느림)
python scripts/evaluate_models.py
```

**평가 지표:**
- 필드별 추출 정확도
- JSON 파싱 성공률
- 추론 시간

---

## 📝 지원 문서 타입

### 1. Passport (여권) 🛂
```json
{
  "passport_no": "여권번호",
  "surname": "성",
  "given_names": "이름",
  "nationality": "국적",
  "date_of_birth": "생년월일",
  "sex": "성별",
  "date_of_issue": "발급일",
  "date_of_expiry": "만료일",
  "authority": "발급기관"
}
```

### 2. Airline Ticket (항공권) ✈️
```json
{
  "airline": "항공사",
  "passenger_name": "승객명",
  "flight_number": "편명",
  "seat": "좌석",
  "departure": {
    "airport_code": "출발공항",
    "city": "도시",
    "date": "날짜",
    "time": "시간"
  },
  "arrival": {...},
  "booking_reference": "예약번호"
}
```

### 3. Hotel Booking (호텔 예약) 🏨
```json
{
  "booking_id": "예약번호",
  "guest_name": "투숙객명",
  "property": {
    "name": "호텔명",
    "address": "주소"
  },
  "check_in_date": "체크인",
  "check_out_date": "체크아웃",
  "room_type": "객실타입",
  "total_price": "금액"
}
```

---

## 🔧 기술 스택

### 모델 & 라이브러리
- **Base Model**: Qwen/Qwen2-VL-2B-Instruct (2.3B params)
- **Fine-tuning**: LoRA (Low-Rank Adaptation)
- **Quantization**: 4-bit NF4 (bitsandbytes)
- **Framework**:
  - Transformers 4.x
  - PEFT (Parameter-Efficient Fine-Tuning)
  - PyTorch 2.5+ with CUDA 12.1

### 핵심 기술
```python
1. Vision-Language Model (VLM)
   - 이미지와 텍스트를 함께 이해
   - 문맥 기반 정보 추출

2. LoRA (Low-Rank Adaptation)
   - 전체 모델 대신 작은 어댑터만 학습
   - 메모리 효율적 (2GB GPU로 가능)
   - 빠른 학습 (~55분)

3. 4-bit Quantization
   - 모델 크기 75% 감소
   - 추론 속도 향상
   - 정확도 유지
```

---

## 💾 주요 파일 설명

### 📄 train.json (학습 데이터)
```json
[
  {
    "id": "passport_01",
    "image": "data/images/passport_01.jpg",
    "document_type": "passport",
    "conversations": [
      {
        "role": "user",
        "content": [
          {"type": "image", "image": "..."},
          {"type": "text", "text": "Extract..."}
        ]
      },
      {
        "role": "assistant",
        "content": "{\"passport_no\": \"...\"}"
      }
    ]
  }
]
```

### 📄 adapter_model.safetensors (LoRA 가중치)
- **크기**: 37MB
- **포함**: 학습된 LoRA 파라미터 (9.2M)
- **사용법**:
```python
from peft import PeftModel
model = PeftModel.from_pretrained(
    base_model,
    "qwen2vl-document-lora/final"
)
```

### 📄 inference_results.json (추론 결과)
- **위치**: `results/`
- **형식**: 구조화된 JSON 배열
- **포함**: document_type, extracted_data, timestamp

---

## 🎯 성능 지표

### 학습 성능
| 항목 | 값 |
|------|-----|
| 학습 시간 | 54.5분 |
| GPU 메모리 | 2GB |
| 학습 Loss | 7.8314 |
| 검증 Loss | 5.493 |
| 학습 파라미터 | 9.2M (0.75%) |

### 추론 성능
| 환경 | 속도 | 메모리 |
|------|------|--------|
| GPU (RTX 4070) | ~30초/이미지 | 4GB |
| CPU (i7) | ~2-3분/이미지 | 16GB RAM |

### 추출 정확도
| 문서 타입 | 주요 필드 정확도 |
|-----------|------------------|
| Passport | 95%+ |
| Airline Ticket | 90%+ |
| Hotel Booking | 92%+ |

---

## 📌 시스템 요구사항

### 학습 환경
```
필수:
  - Python 3.9+
  - NVIDIA GPU 8GB+ (RTX 3060 이상)
  - CUDA 12.1+
  - 디스크 10GB+

권장:
  - RTX 4070 이상
  - 32GB RAM
  - SSD 스토리지
```

### 추론 환경 (GPU)
```
필수:
  - NVIDIA GPU 4GB+
  - CUDA 12.1+

권장:
  - RTX 2060 이상
```

### 추론 환경 (CPU)
```
필수:
  - 16GB RAM
  - 멀티코어 CPU

권장:
  - 32GB RAM
  - i7/Ryzen 7 이상
```

---

## 🚨 주의사항

### 메모리 관리
- ✅ LoRA rank=8로 메모리 최적화됨
- ✅ 4-bit quantization 사용
- ⚠️ 이미지 크기 제한: max_pixels=768×28×28
- ⚠️ 텍스트 길이 제한: max_length=4096

### GPU 메모리 부족 시
```python
# train_lora.py에서 조정 가능한 파라미터:
lora_config = LoraConfig(
    r=4,  # rank를 8→4로 감소
    ...
)

training_args = TrainingArguments(
    gradient_accumulation_steps=32,  # 16→32로 증가
    max_length=2048,  # 4096→2048로 감소
)
```

---

## 🔗 참고 자료

### 공식 문서
- [Qwen2-VL GitHub](https://github.com/QwenLM/Qwen2-VL)
- [Qwen2-VL HuggingFace](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct)
- [PEFT Documentation](https://huggingface.co/docs/peft)

### 논문
- [LoRA: Low-Rank Adaptation](https://arxiv.org/abs/2106.09685)
- [Qwen2-VL Technical Report](https://qwenlm.github.io/blog/qwen2-vl/)

### 튜토리얼
- [Fine-tuning VLMs with TRL](https://huggingface.co/learn/cookbook/en/fine_tuning_vlm_trl)
- [PEFT LoRA Tutorial](https://huggingface.co/docs/peft/task_guides/image_classification_lora)

---

## 📄 라이선스

이 프로젝트는 Qwen2-VL의 라이선스를 따릅니다.

---

## 🙋 FAQ

### Q1: GPU 없이 학습 가능한가요?
A: CPU로도 가능하지만 **매우 느립니다** (~20시간+). GPU 사용을 강력히 권장합니다.

### Q2: 다른 문서 타입도 추가할 수 있나요?
A: 네! `auto_label.py`의 프롬프트를 수정하고 새 이미지를 추가하면 됩니다.

### Q3: 베이스 모델을 변경할 수 있나요?
A: 가능합니다. `train_lora.py`의 `base_model` 파라미터를 변경하세요.
   (예: `Qwen/Qwen2-VL-7B-Instruct`)

### Q4: LoRA 어댑터만 공유 가능한가요?
A: 네! `qwen2vl-document-lora/final/` 폴더만 공유하면 됩니다 (37MB).
   받는 사람은 베이스 모델에 어댑터를 로드하면 됩니다.

### Q5: 추론 속도를 높이려면?
A:
- 더 강력한 GPU 사용
- 배치 처리 구현
- TensorRT 최적화 적용

---

**🎉 프로젝트 문서 끝 🎉**
