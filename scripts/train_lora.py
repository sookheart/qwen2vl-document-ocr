# scripts/train_lora.py
"""
Qwen2-VL LoRA Fine-tuning - 최종 안정화 버전
"""
import torch
import sys
import os
import gc
from transformers import (
    Qwen2VLForConditionalGeneration,
    AutoProcessor,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    TrainerCallback
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from PIL import Image
import json
# qwen_vl_utils는 더 이상 필요하지 않음

# ===== GPU 필수 체크 =====
print("="*80)
print("🔍 GPU 환경 체크")
print("="*80)

if not torch.cuda.is_available():
    print("\n❌ CUDA를 사용할 수 없습니다!")
    print("\n🔧 해결 방법:")
    print("1. pip uninstall torch torchvision torchaudio -y")
    print("2. pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")
    print("3. 다시 실행하세요")
    print("\n⚠️  CPU 모드로는 학습이 불가능합니다 (20시간+ 소요)")
    sys.exit(1)

print(f"✅ PyTorch: {torch.__version__}")
print(f"✅ GPU: {torch.cuda.get_device_name(0)}")
print(f"✅ CUDA: {torch.version.cuda}")
print(f"✅ VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
print("="*80 + "\n")

# ===== GPU 메모리 모니터링 콜백 =====
class GPUMemoryCallback(TrainerCallback):
    """GPU 메모리 사용량 모니터링"""
    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % 10 == 0:
            allocated = torch.cuda.memory_allocated() / 1024**3
            reserved = torch.cuda.memory_reserved() / 1024**3
            print(f"  💾 [Step {state.global_step}] GPU 메모리: {allocated:.2f}GB (예약: {reserved:.2f}GB)")

# ===== Collate Function =====
def collate_fn_factory(processor):
    """배치 데이터 처리 함수 생성 - Vision 모델용"""
    def collate_fn(batch):
        """배치 데이터를 처리하여 모델 입력 형식으로 변환"""
        images = [item['image'] for item in batch]
        texts = [item['text'] for item in batch]

        # processor로 이미지와 텍스트를 함께 처리
        # 메모리 최적화: max_length 제한
        processed = processor(
            images=images,
            text=texts,
            padding=True,
            truncation=True,
            max_length=4096,  # 메모리 절약을 위해 제한
            return_tensors="pt"
        )

        # labels 생성 (input_ids 복사)
        processed['labels'] = processed['input_ids'].clone()

        # padding 토큰을 -100으로 마스킹
        processed['labels'][processed['input_ids'] == processor.tokenizer.pad_token_id] = -100

        return processed

    return collate_fn

# ===== Dataset =====
class DocumentDataset(torch.utils.data.Dataset):
    """문서 OCR 데이터셋"""

    def __init__(self, json_path, processor):
        with open(json_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        self.processor = processor

        print(f"✅ 데이터셋 로드: {len(self.data)}개 샘플")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        conversations = item['conversations']

        # 이미지 경로
        user_content = conversations[0]['content']
        image_path = None
        text_prompt = ""

        for content in user_content:
            if content['type'] == 'image':
                image_path = content['image']
            elif content['type'] == 'text':
                text_prompt = content['text']

        # 이미지 로드
        try:
            if not os.path.exists(image_path):
                raise FileNotFoundError(f"이미지 없음: {image_path}")
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            print(f"⚠️  [{idx}] 이미지 로드 실패: {image_path} - {e}")
            # 더미 이미지
            image = Image.new('RGB', (224, 224), color='gray')

        # Assistant 응답
        assistant_response = conversations[1]['content']

        # 메시지 구성
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": text_prompt}
                ]
            },
            {
                "role": "assistant",
                "content": assistant_response
            }
        ]

        # chat template 적용
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False
        )

        # 이미지와 텍스트만 반환 (collate_fn에서 처리)
        return {
            'image': image,
            'text': text
        }

# ===== Main Training Function =====
def train_lora(
    train_file="data/train.json",
    valid_file="data/valid.json",
    output_dir="./qwen2vl-document-lora",
    base_model="Qwen/Qwen2-VL-2B-Instruct"
):
    """LoRA Fine-tuning 실행"""
    
    print("="*80)
    print("🚀 LoRA Fine-tuning 시작")
    print("="*80)
    
    # GPU 메모리 정리
    gc.collect()
    torch.cuda.empty_cache()
    
    # 1. 모델 로드
    print("\n📦 모델 로딩 중...")
    
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4"
    )
    
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16,
    )
    
    model = prepare_model_for_kbit_training(model)
    
    # LoRA 설정 (메모리 최적화)
    lora_config = LoraConfig(
        r=8,  # 16 → 8로 감소 (메모리 절약)
        lora_alpha=16,  # r의 2배
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    
    model = get_peft_model(model, lora_config)
    
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"✅ LoRA 적용 완료!")
    print(f"   학습 파라미터: {trainable_params:,} / {total_params:,}")
    print(f"   학습 비율: {100 * trainable_params / total_params:.2f}%\n")
    
    # 2. Processor
    processor = AutoProcessor.from_pretrained(
        base_model,
        trust_remote_code=True,
        min_pixels=256*28*28,      # 이미지 최소 크기 제한 (메모리 최적화)
        max_pixels=768*28*28       # 이미지 최대 크기 제한 (메모리 최적화)
    )
    # padding side를 left로 설정
    processor.tokenizer.padding_side = "left"
    
    # 3. 데이터셋
    print("📊 데이터셋 준비 중...")
    train_dataset = DocumentDataset(train_file, processor)
    valid_dataset = DocumentDataset(valid_file, processor)
    print()
    
    # 4. 학습 설정
    training_args = TrainingArguments(
        output_dir=output_dir,
        
        # 학습 (메모리 최적화)
        num_train_epochs=15,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=16,  # 8 → 16 (메모리 절약)
        
        # 최적화
        learning_rate=2e-4,
        warmup_steps=20,
        weight_decay=0.01,
        #max_grad_norm=1.0,
        max_grad_norm=0.3,
        lr_scheduler_type="cosine",
        
        # 저장/평가
        save_strategy="steps",
        save_steps=50,
        save_total_limit=2,
        eval_strategy="steps",
        eval_steps=50,
        
        # 로깅
        logging_steps=10,
        logging_dir=f"{output_dir}/logs",
        
        # 메모리 최적화
        fp16=True,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False},
        
        # Windows 최적화
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        dataloader_persistent_workers=False,
        
        # 기타
        remove_unused_columns=False,
        report_to="none",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
    )
    
    # 5. Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        data_collator=collate_fn_factory(processor),
        callbacks=[GPUMemoryCallback()],
    )
    
    # 6. 학습
    print("\n" + "="*80)
    print("🏋️  학습 시작...")
    print("="*80)
    print(f"📊 학습 데이터: {len(train_dataset)}개")
    print(f"📊 검증 데이터: {len(valid_dataset)}개")
    print(f"🔄 Epochs: {training_args.num_train_epochs}")
    print(f"📦 Effective Batch: {training_args.per_device_train_batch_size} x {training_args.gradient_accumulation_steps} = 4")
    print(f"⚡ Learning Rate: {training_args.learning_rate}")
    print(f"💾 Output: {output_dir}")
    print("="*80 + "\n")
    
    try:
        train_result = trainer.train()
        
        # 7. 저장
        print("\n" + "="*80)
        print("💾 최종 모델 저장 중...")
        final_dir = f"{output_dir}/final"
        model.save_pretrained(final_dir)
        processor.save_pretrained(final_dir)
        
        print(f"\n{'='*80}")
        print("✅ 학습 완료!")
        print(f"{'='*80}")
        print(f"📊 Final Loss: {train_result.training_loss:.4f}")
        print(f"⏱️  Training Time: {train_result.metrics['train_runtime']:.2f}초 ({train_result.metrics['train_runtime']/60:.1f}분)")
        print(f"💾 Model Saved: {final_dir}")
        print(f"{'='*80}\n")
        
        return model, processor
        
    except KeyboardInterrupt:
        print("\n⚠️  학습이 사용자에 의해 중단되었습니다.")
        print(f"💾 마지막 체크포인트: {output_dir}")
        return None, None
    except Exception as e:
        print(f"\n❌ 학습 중 에러 발생: {e}")
        import traceback
        traceback.print_exc()
        return None, None

if __name__ == "__main__":
    gc.collect()
    torch.cuda.empty_cache()
    train_lora()
