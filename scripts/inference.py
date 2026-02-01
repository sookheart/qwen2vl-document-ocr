# scripts/inference.py
"""
Fine-tuned 모델로 추론 및 결과 저장
"""
import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from peft import PeftModel
from PIL import Image
from qwen_vl_utils import process_vision_info
import json
import os
from datetime import datetime
import re

def load_finetuned_model(
    base_model="Qwen/Qwen2-VL-2B-Instruct",
    lora_path="./qwen2vl-document-lora/final"
):
    """Fine-tuned 모델 로드"""

    print("="*80)
    print("🔄 Fine-tuned 모델 로딩 중...")
    print("="*80)

    # 4bit 양자화
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4"
    )

    # Base 모델 로드
    print(f"📦 Base 모델 로딩: {base_model}")
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True
    )

    # LoRA 어댑터 로드
    print(f"🔗 LoRA 어댑터 로딩: {lora_path}")
    model = PeftModel.from_pretrained(model, lora_path)
    model.eval()

    # Processor 로드
    processor = AutoProcessor.from_pretrained(base_model, trust_remote_code=True)

    print("✅ 로딩 완료!\n")
    return model, processor

def parse_json_from_text(text):
    """텍스트에서 JSON 추출 및 파싱"""
    # ```json ... ``` 형태에서 JSON 추출
    json_match = re.search(r'```json\s*(.*?)\s*```', text, re.DOTALL)
    if json_match:
        json_str = json_match.group(1)
        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            pass

    # 직접 JSON 파싱 시도
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None

def extract_document(image_path, model, processor, document_type="auto"):
    """문서에서 정보 추출"""

    print(f"📄 처리 중: {image_path}")

    # 이미지 로드
    image = Image.open(image_path).convert('RGB')

    # 프롬프트
    if document_type == "auto":
        prompt = "Extract all information from this document in JSON format."
    else:
        prompt = f"Extract all information from this {document_type} document in JSON format."

    # 메시지 구성
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt}
        ]
    }]

    # 처리
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt"
    ).to("cuda")

    # 생성
    print("🔍 추론 중...")
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=1024,
            temperature=0.1,
            do_sample=False,
            repetition_penalty=1.1
        )

    generated_ids = [
        output_ids[len(input_ids):]
        for input_ids, output_ids in zip(inputs.input_ids, output_ids)
    ]

    output_text = processor.batch_decode(
        generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )[0]

    print("✅ 완료!\n")

    # JSON 파싱
    parsed_data = parse_json_from_text(output_text)
    if parsed_data:
        return parsed_data
    else:
        return {"raw_text": output_text}

def test_model(output_file="results/inference_results.json"):
    """모델 테스트 및 결과 저장"""

    # 결과 저장 디렉토리 생성
    os.makedirs("results", exist_ok=True)

    # 모델 로드
    model, processor = load_finetuned_model()

    # 테스트 이미지
    test_images = [
        ("data/test_images/passport_02.jpg", "passport"),
        ("data/test_images/airplane_ticket_02.jpg", "airline_ticket"),
        ("data/test_images/hotel_confirm_02.jpg", "hotel_booking"),
    ]

    print("="*80)
    print("🧪 모델 테스트 시작")
    print("="*80 + "\n")

    all_results = []

    for img_path, doc_type in test_images:
        print("="*80)
        print(f"📋 테스트: {img_path}")
        print(f"📝 문서 타입: {doc_type}")
        print("="*80)

        # 이미지 파일 존재 확인
        if not os.path.exists(img_path):
            print(f"⚠️  이미지 파일이 없습니다: {img_path}\n")
            continue

        extracted_data = extract_document(img_path, model, processor, doc_type)

        # 결과 구성
        result = {
            "document_type": doc_type,
            "image_path": img_path,
            "extracted_data": extracted_data,
            "timestamp": datetime.now().isoformat()
        }

        all_results.append(result)

        print("📊 추출 결과:")
        print(json.dumps(extracted_data, indent=2, ensure_ascii=False))
        print("\n")

    # 결과 저장
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print("="*80)
    print(f"✅ 결과가 {output_file}에 저장되었습니다.")
    print("="*80)

    return all_results

if __name__ == "__main__":
    # GPU 메모리 정리
    import gc
    gc.collect()
    torch.cuda.empty_cache()

    # 테스트 실행
    test_model()
