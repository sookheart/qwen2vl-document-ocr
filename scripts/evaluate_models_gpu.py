# scripts/evaluate_models_gpu.py
"""
GPU 기반 모델 성능 비교 평가
"""
import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from peft import PeftModel
from PIL import Image
from qwen_vl_utils import process_vision_info
import json
import time
import gc
from pathlib import Path
from collections import defaultdict

class ModelEvaluatorGPU:
    """GPU 기반 모델 평가 클래스"""
    
    def __init__(self, base_model_name="Qwen/Qwen2-VL-2B-Instruct"):
        self.base_model_name = base_model_name
        self.base_model = None
        self.finetuned_model = None
        self.processor = None
        
        # GPU 확인
        if not torch.cuda.is_available():
            print("❌ GPU를 사용할 수 없습니다!")
            print("💡 CPU 버전을 사용하세요: evaluate_models.py")
            exit(1)
        
        print(f"✅ GPU: {torch.cuda.get_device_name(0)}")
        print(f"✅ VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f}GB\n")
    
    def load_base_model(self):
        """Base 모델 로드 (GPU, 4bit)"""
        print("📦 Base 모델 로딩...")
        
        # GPU 메모리 정리
        gc.collect()
        torch.cuda.empty_cache()
        
        # 4bit Quantization 설정
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )
        
        self.base_model = Qwen2VLForConditionalGeneration.from_pretrained(
            self.base_model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.float16,
        )
        self.base_model.eval()
        print("✅ Base 모델 로드 완료\n")
    
    def load_finetuned_model(self, lora_path="./qwen2vl-document-lora/final"):
        """Fine-tuned 모델 로드 (GPU, 4bit + LoRA)"""
        print("📦 Fine-tuned 모델 로딩...")
        
        # GPU 메모리 정리
        gc.collect()
        torch.cuda.empty_cache()
        
        # 4bit Quantization 설정
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )
        
        # Base 모델 로드
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            self.base_model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.float16,
        )
        
        # LoRA 적용
        try:
            self.finetuned_model = PeftModel.from_pretrained(model, lora_path)
            self.finetuned_model.eval()
            print("✅ Fine-tuned 모델 로드 완료\n")
            return True
        except Exception as e:
            print(f"❌ Fine-tuned 모델 로드 실패: {e}")
            return False
    
    def load_processor(self):
        """Processor 로드"""
        self.processor = AutoProcessor.from_pretrained(
            self.base_model_name,
            trust_remote_code=True
        )
    
    def extract_text(self, model, image_path, prompt="Extract all information from this document in JSON format."):
        """GPU에서 텍스트 추출 (고속)"""
        
        # 이미지 로드
        image = Image.open(image_path).convert('RGB')
        
        # 메시지 구성
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt}
            ]
        }]
        
        # 처리
        text = self.processor.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            return_tensors="pt"
        )
        
        # GPU로 이동
        inputs = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v 
                  for k, v in inputs.items()}
        
        # 추론 (시간 측정)
        start_time = time.time()
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=1024,
                temperature=0.1,
                do_sample=False,
            )
        inference_time = time.time() - start_time
        
        # 디코딩
        generated_ids = [output_ids[len(input_ids):] for input_ids, output_ids in zip(inputs['input_ids'], output_ids)]
        output_text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        
        # JSON 파싱
        try:
            if "```json" in output_text:
                output_text = output_text.split("```json")[1].split("```")[0].strip()
            elif "```" in output_text:
                output_text = output_text.split("```")[1].split("```")[0].strip()
            
            result = json.loads(output_text)
        except:
            result = {"raw_text": output_text}
        
        return result, inference_time
    
    def calculate_metrics(self, predicted, ground_truth):
        """평가 지표 계산"""
        
        try:
            import Levenshtein
        except ImportError:
            print("⚠️  python-Levenshtein 설치 필요: pip install python-Levenshtein")
            return {"error": "Levenshtein not installed"}
        
        metrics = {
            "exact_match": 0,
            "field_accuracy": 0,
            "edit_distance": 0,
            "normalized_edit_distance": 0,
            "missing_fields": [],
            "incorrect_fields": [],
            "correct_fields": []
        }
        
        # JSON이 아닌 경우
        if "raw_text" in predicted:
            pred_str = predicted["raw_text"]
            gt_str = json.dumps(ground_truth, ensure_ascii=False)
            
            edit_dist = Levenshtein.distance(pred_str, gt_str)
            metrics["edit_distance"] = edit_dist
            metrics["normalized_edit_distance"] = edit_dist / max(len(pred_str), len(gt_str), 1)
            return metrics
        
        # 필드별 비교
        total_fields = len(ground_truth)
        correct_fields = 0
        
        for field, gt_value in ground_truth.items():
            if field in predicted:
                pred_value = predicted[field]
                
                # 값 비교 (문자열로 변환)
                pred_str = str(pred_value).strip().lower()
                gt_str = str(gt_value).strip().lower()
                
                if pred_str == gt_str:
                    correct_fields += 1
                    metrics["correct_fields"].append(field)
                else:
                    # Edit distance 계산
                    edit_dist = Levenshtein.distance(pred_str, gt_str)
                    similarity = 1 - (edit_dist / max(len(pred_str), len(gt_str), 1))
                    
                    # 90% 이상 유사하면 부분 점수
                    if similarity >= 0.9:
                        correct_fields += 0.5
                    
                    metrics["incorrect_fields"].append({
                        "field": field,
                        "predicted": pred_value,
                        "ground_truth": gt_value,
                        "similarity": similarity
                    })
            else:
                metrics["missing_fields"].append(field)
        
        # 정확도 계산
        metrics["field_accuracy"] = correct_fields / total_fields if total_fields > 0 else 0
        metrics["exact_match"] = 1 if correct_fields == total_fields else 0
        
        return metrics
    
    def evaluate_dataset(self, test_data_path="data/test_set.json"):
        """전체 테스트셋 평가 (GPU 고속)"""
        
        # 테스트 데이터 로드
        with open(test_data_path, 'r', encoding='utf-8') as f:
            test_data = json.load(f)
        
        print("="*80)
        print(f"📊 GPU 평가 시작: {len(test_data)}개 샘플")
        print("="*80)
        
        base_results = []
        finetuned_results = []
        
        total_start = time.time()
        
        for idx, item in enumerate(test_data, 1):
            image_path = item["image"]
            ground_truth = item["ground_truth"]
            
            print(f"\n[{idx}/{len(test_data)}] {Path(image_path).name}")
            
            # Base 모델 평가
            print("  🔵 Base 모델 추론 중...")
            try:
                base_pred, base_time = self.extract_text(self.base_model, image_path)
                base_metrics = self.calculate_metrics(base_pred, ground_truth)
                base_metrics["inference_time"] = base_time
                base_results.append(base_metrics)
                print(f"     ✅ 정확도: {base_metrics.get('field_accuracy', 0):.2%} | 시간: {base_time:.2f}초")
            except Exception as e:
                print(f"     ❌ 에러: {e}")
                base_results.append({"error": str(e)})
            
            # Fine-tuned 모델 평가
            print("  🟢 Fine-tuned 모델 추론 중...")
            try:
                ft_pred, ft_time = self.extract_text(self.finetuned_model, image_path)
                ft_metrics = self.calculate_metrics(ft_pred, ground_truth)
                ft_metrics["inference_time"] = ft_time
                finetuned_results.append(ft_metrics)
                print(f"     ✅ 정확도: {ft_metrics.get('field_accuracy', 0):.2%} | 시간: {ft_time:.2f}초")
            except Exception as e:
                print(f"     ❌ 에러: {e}")
                finetuned_results.append({"error": str(e)})
            
            # GPU 메모리 정리
            if idx % 5 == 0:
                gc.collect()
                torch.cuda.empty_cache()
        
        total_time = time.time() - total_start
        
        print(f"\n⏱️  총 평가 시간: {total_time:.2f}초 ({total_time/60:.1f}분)")
        
        # 종합 통계
        summary = self.summarize_results(base_results, finetuned_results)
        
        return summary, base_results, finetuned_results
    
    def summarize_results(self, base_results, finetuned_results):
        """결과 요약"""
        
        def avg(results, key):
            values = [r[key] for r in results if key in r and not isinstance(r.get(key), str)]
            return sum(values) / len(values) if values else 0
        
        summary = {
            "base_model": {
                "avg_field_accuracy": avg(base_results, "field_accuracy"),
                "avg_exact_match": avg(base_results, "exact_match"),
                "avg_inference_time": avg(base_results, "inference_time"),
                "total_samples": len(base_results)
            },
            "finetuned_model": {
                "avg_field_accuracy": avg(finetuned_results, "field_accuracy"),
                "avg_exact_match": avg(finetuned_results, "exact_match"),
                "avg_inference_time": avg(finetuned_results, "inference_time"),
                "total_samples": len(finetuned_results)
            }
        }
        
        # 개선도 계산
        summary["improvement"] = {
            "field_accuracy": summary["finetuned_model"]["avg_field_accuracy"] - summary["base_model"]["avg_field_accuracy"],
            "exact_match": summary["finetuned_model"]["avg_exact_match"] - summary["base_model"]["avg_exact_match"],
            "speed": summary["base_model"]["avg_inference_time"] - summary["finetuned_model"]["avg_inference_time"]
        }
        
        return summary
    
    def print_summary(self, summary):
        """결과 출력"""
        
        print("\n" + "="*80)
        print("📊 평가 결과 요약")
        print("="*80)
        
        # Base 모델
        print("\n🔵 Base 모델:")
        print(f"  평균 필드 정확도: {summary['base_model']['avg_field_accuracy']:.2%}")
        print(f"  완전 일치율: {summary['base_model']['avg_exact_match']:.2%}")
        print(f"  평균 추론 시간: {summary['base_model']['avg_inference_time']:.2f}초")
        
        # Fine-tuned 모델
        print("\n🟢 Fine-tuned 모델:")
        print(f"  평균 필드 정확도: {summary['finetuned_model']['avg_field_accuracy']:.2%}")
        print(f"  완전 일치율: {summary['finetuned_model']['avg_exact_match']:.2%}")
        print(f"  평균 추론 시간: {summary['finetuned_model']['avg_inference_time']:.2f}초")
        
        # 개선도
        print("\n📈 개선도:")
        acc_improvement = summary['improvement']['field_accuracy']
        em_improvement = summary['improvement']['exact_match']
        
        print(f"  필드 정확도: {acc_improvement:+.2%} {'✅ 개선' if acc_improvement > 0 else '❌ 하락'}")
        print(f"  완전 일치율: {em_improvement:+.2%} {'✅ 개선' if em_improvement > 0 else '❌ 하락'}")
        
        print("="*80)

def create_test_set():
    """테스트셋 생성"""
    
    print("📝 테스트셋 생성 중...")
    
    # Valid 데이터 로드
    with open("data/valid.json", 'r', encoding='utf-8') as f:
        valid_data = json.load(f)
    
    # 테스트 형식으로 변환
    test_set = []
    for item in valid_data:
        # 이미지 경로
        image_path = item['conversations'][0]['content'][0]['image']
        
        # Ground truth
        ground_truth_text = item['conversations'][1]['content']
        
        # JSON 파싱
        try:
            if "```json" in ground_truth_text:
                ground_truth_text = ground_truth_text.split("```json")[1].split("```")[0].strip()
            ground_truth = json.loads(ground_truth_text)
        except Exception as e:
            print(f"⚠️  JSON 파싱 실패: {image_path} - {e}")
            continue
        
        test_set.append({
            "image": image_path,
            "ground_truth": ground_truth
        })
    
    # 저장
    with open("data/test_set.json", 'w', encoding='utf-8') as f:
        json.dump(test_set, f, ensure_ascii=False, indent=2)
    
    print(f"✅ 테스트셋 생성 완료: {len(test_set)}개 샘플")
    print(f"💾 저장 위치: data/test_set.json\n")
    
    return test_set

def main():
    """메인 실행"""
    
    print("="*80)
    print("🎮 GPU 기반 모델 성능 비교 평가")
    print("="*80)
    
    # 1. 테스트셋 생성
    if not Path("data/test_set.json").exists():
        create_test_set()
    
    # 2. 평가자 초기화
    evaluator = ModelEvaluatorGPU()
    
    # 3. 모델 로드
    evaluator.load_base_model()
    
    if not evaluator.load_finetuned_model():
        print("❌ Fine-tuned 모델을 찾을 수 없습니다.")
        print("💡 먼저 학습을 완료해주세요.")
        return
    
    evaluator.load_processor()
    
    # 4. 평가 실행
    summary, base_results, ft_results = evaluator.evaluate_dataset()
    
    # 5. 결과 출력
    evaluator.print_summary(summary)
    
    # 6. 상세 결과 저장
    with open("evaluation_results_gpu.json", 'w', encoding='utf-8') as f:
        json.dump({
            "summary": summary,
            "base_results": base_results,
            "finetuned_results": ft_results
        }, f, ensure_ascii=False, indent=2)
    
    print("\n💾 상세 결과 저장: evaluation_results_gpu.json")
    
    # GPU 메모리 정리
    gc.collect()
    torch.cuda.empty_cache()

if __name__ == "__main__":
    # Levenshtein 확인
    try:
        import Levenshtein
    except ImportError:
        print("❌ python-Levenshtein이 설치되지 않았습니다.")
        print("설치: pip install python-Levenshtein")
        exit(1)
    
    main()