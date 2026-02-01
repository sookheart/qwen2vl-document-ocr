# scripts/split_dataset.py
"""
전체 데이터셋을 train/valid로 분할
"""
import json
import random

def split_dataset(
    input_file="data/train_full.json",
    train_file="data/train.json",
    valid_file="data/valid.json",
    valid_ratio=0.2,
    seed=42
):
    """데이터셋을 train/valid로 분할"""
    
    print("="*80)
    print("✂️  데이터셋 분할 시작")
    print("="*80)
    
    # 데이터 로드
    with open(input_file, 'r', encoding='utf-8') as f:
        full_data = json.load(f)
    
    print(f"✅ 전체 데이터 로드: {len(full_data)}개\n")
    
    # 원본 이미지별로 그룹화 (증강 이미지는 원본과 같은 split에)
    groups = {}
    for item in full_data:
        if item.get('is_augmented'):
            # 증강 이미지는 원본 기준으로 그룹화
            key = item['source_image']
        else:
            # 원본 이미지
            key = item['filename']
        
        if key not in groups:
            groups[key] = []
        groups[key].append(item)
    
    print(f"📦 그룹 생성: {len(groups)}개 (각 그룹은 원본 + 증강)\n")
    
    # 그룹을 train/valid로 분할
    random.seed(seed)
    group_keys = list(groups.keys())
    random.shuffle(group_keys)
    
    split_idx = int(len(group_keys) * (1 - valid_ratio))
    train_keys = group_keys[:split_idx]
    valid_keys = group_keys[split_idx:]
    
    # 데이터 분할
    train_data = []
    valid_data = []
    
    for key in train_keys:
        train_data.extend(groups[key])
    
    for key in valid_keys:
        valid_data.extend(groups[key])
    
    # 저장
    print(f"💾 저장 중...")
    with open(train_file, 'w', encoding='utf-8') as f:
        json.dump(train_data, f, ensure_ascii=False, indent=2)
    
    with open(valid_file, 'w', encoding='utf-8') as f:
        json.dump(valid_data, f, ensure_ascii=False, indent=2)
    
    print(f"\n{'='*80}")
    print(f"✅ 분할 완료!")
    print(f"📊 통계:")
    print(f"   - 전체: {len(full_data)}개")
    print(f"   - 학습: {len(train_data)}개 ({len(train_data)/len(full_data)*100:.1f}%)")
    print(f"   - 검증: {len(valid_data)}개 ({len(valid_data)/len(full_data)*100:.1f}%)")
    print(f"\n💾 저장 위치:")
    print(f"   - {train_file}")
    print(f"   - {valid_file}")
    print(f"{'='*80}\n")

if __name__ == "__main__":
    split_dataset()
