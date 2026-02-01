# scripts/inference_cpu_optimized.py
"""
CPU 성능 최적화 버전
"""
import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from peft import PeftModel
from PIL import Image
from qwen_vl_utils import process_vision_info
import json
import time

# ===== PyTorch 최적화 설정 =====
torch.set_num_threads(4)  # CPU 코어 수에 맞게 조정
torch.set_grad_enabled(False)  # Gradient 비활성화

def load_finetuned_model_cpu_optimized(
    base_model="Qwen/Qwen2-VL-2B-Instruct",
    lora_path="./qwen2vl-document-lora/final"
):
    """최적화된 CPU 모델 로드"""
    
    print("🔄 최적화된 CPU 모드로 로딩...")
    
    # 모델 로드
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        base_model,
        torch_dtype=torch.float32,
        device_map="cpu",
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        use_cache=True,  # ✅ KV 캐시 활성화
    )
    
    # LoRA 로드
    try:
        model = PeftModel.from_pretrained(model, lora_path)
    except:
        print("⚠️  Base 모델만 사용")
    
    model.eval()
    
    # 모델 최적화
    if hasattr(torch, 'compile'):
        print("⚡ torch.compile() 적용 중... (첫 추론은 느릴 수 있음)")
        model = torch.compile(model, mode='reduce-overhead')
    
    processor = AutoProcessor.from_pretrained(base_model, trust_remote_code=True)
    
    print("✅ 로딩 완료!\n")
    return model, processor

def extract_document_cpu_fast(
    image_path,
    model,
    processor,
    document_type="auto"
):
    """빠른 CPU 추론"""
    
    print(f"📄 {image_path}")
    
    # 이미지 로드 및 리사이즈 (메모리 절약)
    image = Image.open(image_path).convert('RGB')
    
    # 너무 큰 이미지는 리사이즈
    max_size = 1024
    if max(image.size) > max_size:
        ratio = max_size / max(image.size)
        new_size = tuple(int(dim * ratio) for dim in image.size)
        image = image.resize(new_size, Image.LANCZOS)
        print(f"  📏 리사이즈: {new_size}")
    
    # 메시지 구성
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": "Extract all information from this document in JSON format."}
        ]
    }]
    
    # 처리
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        return_tensors="pt"
    )
    
    # 추론
    print("  🔍 추론 중...")
    start = time.time()
    
    with torch.no_grad(), torch.cpu.amp.autocast():  # ✅ Mixed precision
        output_ids = model.generate(
            **inputs,
            max_new_tokens=512,  # ✅ 줄임 (빠르게)
            temperature=0.1,
            do_sample=False,
            num_beams=1,  # ✅ Beam search 비활성화 (빠르게)
        )
    
    elapsed = time.time() - start
    
    # 디코딩
    generated_ids = [output_ids[len(input_ids):] for input_ids, output_ids in zip(inputs.input_ids, output_ids)]
    output_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    
    print(f"  ✅ 완료: {elapsed:.1f}초")
    
    # JSON 파싱
    try:
        if "```json" in output_text:
            output_text = output_text.split("```json")[1].split("```")[0].strip()
        result = json.loads(output_text)
        return result
    except:
        return {"raw_text": output_text}

# 사용 예시
if __name__ == "__main__":
    model, processor = load_finetuned_model_cpu_optimized()
    result = extract_document_cpu_fast("data/test_images/passport_02.png", model, processor)
    print(json.dumps(result, indent=2, ensure_ascii=False))