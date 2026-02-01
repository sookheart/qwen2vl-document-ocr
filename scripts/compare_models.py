# scripts/compare_models.py
"""
Base 모델 vs Fine-tuned 모델 성능 비교
"""
import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from peft import PeftModel
from PIL import Image
from qwen_vl_utils import process_vision_info
import json
import time

def load_base_model():
    """Base 모델 로드"""
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen2-VL-2B-Instruct",
        torch_dtype=torch.float16,
        device_map="auto"
    )
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2-VL-2B-Instruct")
    return model, processor

def load_finetuned_model():
    """Fine-tuned 모델 로드"""
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen2-VL-2B-Instruct",
        torch_dtype=torch.float16,
        device_map="auto"
    )
    model = PeftModel.from_pretrained(model, "./qwen2vl-document-lora/final")
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2-VL-2B-Instruct")
    return model, processor

def extract(image_path, model, processor):
    """텍스트 추출"""
    image = Image.open(image_path).convert('RGB')
    
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": "Extract all information from this document in JSON format."}
        ]
    }]
    
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(text=[text], images=image_inputs, videos=video_inputs, return_tensors="pt").to("cuda")
    
    start = time.time()
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=1024, temperature=0.1)
    inference_time = time.time() - start
    
    generated_ids = [output_ids[len(input_ids):] for input_ids, output_ids in zip(inputs.input_ids, output_ids)]
    output_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    
    return output_text, inference_time

def compare():
    """성능 비교"""
    print("="*80)
    print("📊 Base vs Fine-tuned 모델 비교")
    print("="*80)
    
    # 모델 로드
    print("\n📦 Base 모델 로딩...")
    base_model, base_processor = load_base_model()
    
    print("📦 Fine-tuned 모델 로딩...")
    ft_model, ft_processor = load_finetuned_model()
    
    # 테스트 이미지
    test_image = "data/images/passport_02.png"
    
    print(f"\n🧪 테스트 이미지: {test_image}\n")
    
    # Base 모델 테스트
    print("="*80)
    print("1️⃣  Base 모델")
    print("="*80)
    base_result, base_time = extract(test_image, base_model, base_processor)
    print(f"⏱️  추론 시간: {base_time:.2f}초")
    print(f"📄 결과:\n{base_result}\n")
    
    # Fine-tuned 모델 테스트
    print("="*80)
    print("2️⃣  Fine-tuned 모델")
    print("="*80)
    ft_result, ft_time = extract(test_image, ft_model, ft_processor)
    print(f"⏱️  추론 시간: {ft_time:.2f}초")
    print(f"📄 결과:\n{ft_result}\n")
    
    # 비교
    print("="*80)
    print("📊 비교 결과")
    print("="*80)
    print(f"속도 차이: {abs(base_time - ft_time):.2f}초")
    print(f"Base 모델 길이: {len(base_result)} 자")
    print(f"Fine-tuned 모델 길이: {len(ft_result)} 자")

if __name__ == "__main__":
    compare()

