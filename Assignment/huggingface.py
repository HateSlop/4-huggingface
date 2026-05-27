# 환경 설정: 라이브러리 설치 및 임포트
!pip install -q transformers datasets accelerate pandas matplotlib seaborn

import torch
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import load_dataset
from transformers import pipeline

device = 0 if torch.cuda.is_available() else -1
print(f"현재 사용 중인 디바이스: {'GPU (cuda)' if device == 0 else 'CPU'}")

# 데이터셋 로드 및 준비
# 한국어 혐오 표현 데이터셋

print("\n데이터셋을 로드하는 중...")
dataset = load_dataset("smilegate-ai/kor_unsmile")

# 안전하게 가져오기 위해 존재하는 스플릿 체크
available_splits = list(dataset.keys())
target_split = 'valid' if 'valid' in available_splits else available_splits[0]

# 100개 샘플만 추출 (실습용 서브셋)
subset = dataset[target_split].select(range(100))

# 모델 파이프라인 로드
print("\n혐오 표현 분류용 파이프라인 로드 중...")
# 한글 혐오 표현 및 악플 분류에 특화되어 파인튜닝된 KcBERT 모델 활용
model_name = "beomi/beep-kcbert-base-hate"

classifier = pipeline(
    task="text-classification",
    model=model_name,
    device=device
)

# 모델 적용 및 컬럼 추가

print("\n map 함수를 이용해 데이터셋에 모델 적용 중...")

def analyze_hate_speech(batch):
    # '문장' 혹은 'text' 컬럼 유연하게 대응
    text_col = '문장' if '문장' in batch else 'text'
    texts = [text if text is not None else "" for text in batch[text_col]]
    
    # 모델 예측 진행
    predictions = classifier(texts)
    
    # beomi/beep-kcbert-base-hate 모델 결과 매핑
    # 'none'(정상)이면 1, 'hate'나 'offensive'면 0으로 변환하여 정답 컬럼과 일치
    pred_labels = [1 if pred['label'] == 'none' else 0 for pred in predictions]
    pred_scores = [pred['score'] for pred in predictions]
    
    return {
        "pred_clean": pred_labels,
        "pred_score": pred_scores
    }

# map 함수를 활용하여 전체 서브셋 데이터에 배치(Batch) 형태로 적용
result_dataset = subset.map(analyze_hate_speech, batched=True, batch_size=16)

# 결과 분석 및 시각화

print("\n결과 분석 및 시각화 진행 중...")

# 결과를 분석하기 쉽게 Pandas DataFrame으로 변환
results_df = pd.DataFrame(result_dataset)
available_cols = results_df.columns.tolist()

# 실제 데이터셋에 맞춰 텍스트와 실제 정답 컬럼을 동적으로 매핑
text_col = '문장' if '문장' in available_cols else ('text' if 'text' in available_cols else available_cols[0])
actual_col = '정상' if '정상' in available_cols else ('clean' if 'clean' in available_cols else None)

# 실제 정답 컬럼의 값을 안전하게 숫자(0, 1) 타입으로 변환하여 매핑 싱크를 맞춤
results_df[actual_col] = results_df[actual_col].astype(int)

# 데이터 검증을 위한 텍스트 매핑
mapping = {1: "정상(Clean)", 0: "혐오/유해(Hate)"}
results_df['실제_상태'] = results_df[actual_col].map(mapping)
results_df['예측_상태'] = results_df['pred_clean'].map(mapping)

# print("\n--- 최종 예측 결과 샘플 (상위 10개) ---")
# print(results_df[[text_col, '실제_상태', '예측_상태', 'pred_score']].head(10).to_string())

from google.colab import data_table

print("\n--- 최종 예측 결과 샘플 (상위 10개) ---")

# 출력하고 싶은 컬럼만 선택해서 상위 10개 추출
display_df = results_df[[text_col, '실제_상태', '예측_상태', 'pred_score']].head(10)

# 컬럼명 영어 -> 직관적인 한글로 변경
display_df.columns = ['문장 원문', '실제 정답', '모델 예측', '예측 신뢰도(Score)']

# 소수점 4자리까지 깔끔하게 제한
display_df['예측 신뢰도(Score)'] = display_df['예측 신뢰도(Score)'].round(4)

# 코랩 인터랙티브 테이블로 시각화
data_table.enable_dataframe_formatter()
display(display_df)

# 정확도(Accuracy) 측정
accuracy = (results_df[actual_col] == results_df['pred_clean']).mean() * 100
print(f"\n 100개 샘플에 대한 데이터셋 기준 모델 예측 정확도: {accuracy:.2f}%")

# 시각화 (모델이 예측한 정상 문장 vs 혐오 표현 비율)
plt.figure(figsize=(6, 4))
sns.countplot(x='예측_상태', data=results_df, palette='muted', order=["정상(Clean)", "혐오/유해(Hate)"])
plt.title('Predicted Hate Speech Distribution (Kor_UnSmile)')
plt.xlabel('Classification')
plt.ylabel('Count')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()