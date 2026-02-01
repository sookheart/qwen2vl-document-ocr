# scripts/auto_label.py
"""
원본 이미지만 레이블링 (증강 이미지는 제외)
"""
import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from PIL import Image
import json
import os
from pathlib import Path
from qwen_vl_utils import process_vision_info

def auto_label_original_images(image_dir="data/images", output_file="data/labels_original.json"):
    """원본 이미지만 레이블링"""
    
    print("="*80)
    print("🔄 원본 이미지 레이블링 시작")
    print("="*80)
    
    # 모델 로딩
    print("\n📦 Qwen2-VL 모델 로딩 중...")
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen2-VL-2B-Instruct",
        torch_dtype=torch.float16,
        device_map="auto"
    )
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2-VL-2B-Instruct")
    print("✅ 모델 로딩 완료\n")
    
    # 원본 이미지 파일만 찾기 (augmented 폴더 제외)
    image_files = []
    for ext in ['*.png', '*.jpg', '*.jpeg']:
        image_files.extend(Path(image_dir).glob(ext))
    
    # 숨김 파일, augmented 폴더 제외
    image_files = [f for f in image_files if not f.name.startswith('.') and 'augmented' not in str(f)]
    
    print(f"📂 발견된 원본 이미지: {len(image_files)}개")
    for img in image_files[:5]:
        print(f"   - {img.name}")
    if len(image_files) > 5:
        print(f"   ... 외 {len(image_files)-5}개")
    print()
    
    results = []
    failed = []
    
    for idx, img_path in enumerate(image_files, 1):
        print(f"{'='*80}")
        print(f"📄 처리 중 [{idx}/{len(image_files)}]: {img_path.name}")
        print(f"{'='*80}")
        
        try:
            # 문서 타입 추측
            filename_lower = img_path.name.lower()
            if "passport" in filename_lower:
                doc_type = "passport"
                prompt = """Extract all passport information in JSON format. Include:
- passport_no, surname, given_names, nationality
- date_of_birth, sex, date_of_issue, date_of_expiry
- authority, mrz_line1, mrz_line2 (if visible)"""
                
            elif "airplane" in filename_lower or "ticket" in filename_lower or "boarding" in filename_lower:
                doc_type = "airline_ticket"
                prompt = """Extract all airline ticket/boarding pass information in JSON format. Include:
- airline, passenger_name, flight_number, seat, gate
- departure (airport_code, city, date, time)
- arrival (airport_code, city, date, time)
- booking_reference, confirmation_code (if visible)"""
                
            elif "hotel" in filename_lower:
                doc_type = "hotel_booking"
                prompt = """Extract all hotel booking information in JSON format. Include:
- booking_id, guest_name, property (name, address)
- check_in_date, check_out_date, room_type
- total_price, payment_info (if visible)"""
                
            else:
                doc_type = "document"
                prompt = "Extract all text information from this document in JSON format."
            
            # 이미지 로드
            image = Image.open(img_path).convert('RGB')
            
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
            print("🔍 OCR 처리 중...")
            with torch.no_grad():
                output_ids = model.generate(
                    **inputs, 
                    max_new_tokens=1024, 
                    temperature=0.1,
                    do_sample=False
                )
            
            generated_ids = [output_ids[len(input_ids):] for input_ids, output_ids in zip(inputs.input_ids, output_ids)]
            output_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            
            # 결과 저장
            result = {
                "id": img_path.stem,
                "image": str(img_path),
                "filename": img_path.name,
                "document_type": doc_type,
                "label": output_text,
                "conversations": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": f"data/images/{img_path.name}"},
                            {"type": "text", "text": f"Extract all information from this {doc_type} document in JSON format."}
                        ]
                    },
                    {
                        "role": "assistant",
                        "content": output_text
                    }
                ]
            }
            results.append(result)
            
            print(f"✅ 완료: {len(output_text)} 자 추출")
            print(f"📋 타입: {doc_type}")
            print(f"미리보기: {output_text[:150]}...")
            
            # 중간 저장 (5개마다)
            if idx % 5 == 0:
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(results, f, ensure_ascii=False, indent=2)
                print(f"💾 중간 저장 완료 ({len(results)}개)")
            
        except Exception as e:
            print(f"❌ 에러 발생: {str(e)}")
            failed.append({"file": img_path.name, "error": str(e)})
            continue
    
    # 최종 저장
    print(f"\n{'='*80}")
    print("💾 최종 저장 중...")
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"✅ 레이블링 완료!")
    print(f"📊 성공: {len(results)}개")
    print(f"❌ 실패: {len(failed)}개")
    if failed:
        print("실패 목록:")
        for f in failed:
            print(f"   - {f['file']}: {f['error']}")
    print(f"💾 저장 위치: {output_file}")
    print(f"{'='*80}\n")
    
    return results

if __name__ == "__main__":
    auto_label_original_images()