# ============================================================
# 🏢 구인공고 직무 분류 (Zero-Shot Classification)
# 데이터셋 : jacob-hugging-face/job-descriptions
# 모델     : facebook/bart-large-mnli
# ============================================================

# ── 단계 1: 환경 설정 ────────────────────────────────────────

import torch
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import load_dataset
from transformers import (
    pipeline,
    AutoTokenizer,
    AutoModel,
    AutoModelForSequenceClassification,
)
from torch.nn.functional import softmax

device = 0 if torch.cuda.is_available() else -1
print(f"사용 디바이스: {'GPU ✅' if device == 0 else 'CPU ⚠️'}")


# ── 단계 2-1: AutoTokenizer 직접 사용 ────────────────────────

tokenizer = AutoTokenizer.from_pretrained('facebook/bart-large-mnli')

sample_text = "We are looking for a Software Engineer with Python experience."

# 텍스트 → 토큰 ID
encoded = tokenizer(sample_text, return_tensors='pt')
print("[인코딩 결과]")
print("input_ids shape:", encoded['input_ids'].shape)
print("input_ids:", encoded['input_ids'])
print("attention_mask:", encoded['attention_mask'])

# 토큰 ID → 서브워드 문자열
token_ids = encoded['input_ids'][0].tolist()
tokens = tokenizer.convert_ids_to_tokens(token_ids)
print("\n[서브워드 토큰]")
print(tokens)

# 토큰 ID → 원문 복원
decoded = tokenizer.decode(token_ids, skip_special_tokens=True)
print("\n[디코딩 결과]")
print(decoded)


# ── 단계 2-2: AutoModel(바디) vs AutoModelForSequenceClassification(헤드) ──

# 바디만 로드
base_model = AutoModel.from_pretrained('facebook/bart-large-mnli')
base_model.eval()

with torch.no_grad():
    base_output = base_model(**encoded)

print("[AutoModel 출력 - 바디만]")
print("last_hidden_state shape:", base_output.last_hidden_state.shape)

# 분류 헤드까지 로드
cls_model = AutoModelForSequenceClassification.from_pretrained('facebook/bart-large-mnli')
cls_model.eval()

print("\n[AutoModelForSequenceClassification 출력 - 헤드 포함]")
print("분류 클래스:", cls_model.config.id2label)

hypothesis = "This job is for a Software Engineer."
nli_encoded = tokenizer(
    sample_text, hypothesis,
    return_tensors='pt',
    truncation=True,
    max_length=512,
)

with torch.no_grad():
    cls_output = cls_model(**nli_encoded)

logits = cls_output.logits
print("logits:", logits)
print("logits shape:", logits.shape)

probs = softmax(logits, dim=-1)
for label_id, label_name in cls_model.config.id2label.items():
    print(f"  {label_name}: {probs[0][label_id].item():.4f}")


# ── 단계 2-3: 커스텀 파이프라인 구현 ─────────────────────────

class CustomZeroShotClassifier:
    """
    pipeline('zero-shot-classification')의 내부 동작을
    AutoTokenizer + AutoModelForSequenceClassification으로 직접 구현한 클래스.
    NLI(자연어 추론) 방식으로 텍스트를 레이블 없이 분류한다.
    """

    def __init__(self, model_id: str):
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id)
        self.model.eval()

        label2id = {v.upper(): k for k, v in self.model.config.id2label.items()}
        self.entailment_id = label2id.get('ENTAILMENT', 2)
        self.contradiction_id = label2id.get('CONTRADICTION', 0)

    def __call__(self, text: str, candidate_labels: list) -> dict:
        entailment_scores = []

        for label in candidate_labels:
            hypothesis = f"This example is {label}."

            inputs = self.tokenizer(
                text[:512],
                hypothesis,
                return_tensors='pt',
                truncation=True,
                padding=True,
                max_length=512,
            )

            with torch.no_grad():
                logits = self.model(**inputs).logits

            pair_probs = softmax(
                logits[:, [self.contradiction_id, self.entailment_id]], dim=-1
            )
            entailment_scores.append(pair_probs[0][1].item())

        total = sum(entailment_scores)
        normalized = [s / total for s in entailment_scores]

        sorted_pairs = sorted(
            zip(candidate_labels, normalized),
            key=lambda x: x[1],
            reverse=True,
        )
        labels, scores = zip(*sorted_pairs)
        return {'labels': list(labels), 'scores': list(scores)}


# 공식 파이프라인 vs 커스텀 파이프라인 비교
MODEL_ID = 'facebook/bart-large-mnli'
TEST_CATEGORIES = ['Software Engineer', 'Marketing', 'Finance', 'Human Resources']
TEST_TEXT = "We need a backend developer skilled in Python and cloud infrastructure."

official_clf = pipeline('zero-shot-classification', model=MODEL_ID, device=device)
official_result = official_clf(TEST_TEXT, candidate_labels=TEST_CATEGORIES)

custom_clf = CustomZeroShotClassifier(MODEL_ID)
custom_result = custom_clf(TEST_TEXT, candidate_labels=TEST_CATEGORIES)

print("[입력 텍스트]", TEST_TEXT)
print()
print(f"{'레이블':<25} {'공식 파이프라인':>16} {'커스텀 파이프라인':>18}")
print("-" * 62)

official_map = dict(zip(official_result['labels'], official_result['scores']))
custom_map = dict(zip(custom_result['labels'], custom_result['scores']))

for label in TEST_CATEGORIES:
    print(
        f"{label:<25}"
        f"{official_map[label]:>15.4f}"
        f"{custom_map[label]:>18.4f}"
    )

print()
print(f"공식 예측: {official_result['labels'][0]}")
print(f"커스텀 예측: {custom_result['labels'][0]}")


# ── 단계 3: 데이터셋 로드 및 준비 ────────────────────────────

dataset = load_dataset('jacob-hugging-face/job-descriptions')
print(dataset)

print("컬럼 목록:", dataset['train'].column_names)
print("전체 샘플 수:", len(dataset['train']))
print("샘플 미리보기:", dataset['train'][0])

dataset_cleaned = dataset['train'].remove_columns(['model_response', 'description_length'])
subset = dataset_cleaned.select(range(100))
print("정리 후 컬럼:", dataset_cleaned.column_names)
print("서브셋 샘플 수:", len(subset))


# ── 단계 4: 공식 파이프라인으로 전체 분류 ────────────────────

classifier = pipeline('zero-shot-classification', model=MODEL_ID, device=device)

JOB_CATEGORIES = [
    'Software Engineer', 'Data Scientist', 'Web Designer',
    'Marketing', 'Sales', 'Management',
    'Warehouse & Logistics', 'Finance', 'Human Resources', 'Other'
]

sample_text = subset['job_description'][0][:512]
test_result = classifier(sample_text, candidate_labels=JOB_CATEGORIES)
print(f"회사: {subset['company_name'][0]}")
print(f"공고 제목: {subset['position_title'][0]}")
print(f"예측 직무: {test_result['labels'][0]} (확률: {test_result['scores'][0]:.2%})")


# ── 단계 5: dataset.map()으로 전체 적용 ──────────────────────

def classify_job(batch):
    texts = [text[:512] for text in batch['job_description']]
    results = classifier(texts, candidate_labels=JOB_CATEGORIES)
    batch['predicted_category'] = [r['labels'][0] for r in results]
    batch['confidence_score'] = [round(r['scores'][0], 4) for r in results]
    return batch


print("분류 시작...")
result_dataset = subset.map(classify_job, batched=True, batch_size=8, desc="직무 분류 중")
print("분류 완료 ✅")


# ── 단계 6: 결과 분석 및 시각화 ──────────────────────────────

df = pd.DataFrame({
    'company_name': result_dataset['company_name'],
    'position_title': result_dataset['position_title'],
    'predicted_category': result_dataset['predicted_category'],
    'confidence_score': result_dataset['confidence_score'],
})

print("=== 결과 샘플 (10개) ===")
print(df.head(10).to_string(index=False))

category_counts = df['predicted_category'].value_counts()
print("=== 직무 카테고리별 분포 ===")
print(category_counts)

# 시각화 1: 카테고리 분포
plt.figure(figsize=(12, 6))
colors = sns.color_palette('Set2', len(category_counts))
bars = plt.bar(category_counts.index, category_counts.values, color=colors, edgecolor='white', linewidth=0.8)
for bar, val in zip(bars, category_counts.values):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
             str(val), ha='center', va='bottom', fontsize=11, fontweight='bold')
plt.title('구인공고 직무 카테고리 분포', fontsize=16, fontweight='bold', pad=15)
plt.xlabel('직무 카테고리', fontsize=13)
plt.ylabel('공고 수', fontsize=13)
plt.xticks(rotation=30, ha='right', fontsize=11)
plt.tight_layout()
plt.show()

# 시각화 2: 카테고리별 평균 신뢰도
avg_confidence = df.groupby('predicted_category')['confidence_score'].mean().sort_values(ascending=False)
plt.figure(figsize=(12, 5))
colors2 = sns.color_palette('coolwarm', len(avg_confidence))
plt.barh(avg_confidence.index, avg_confidence.values, color=colors2)
for i, val in enumerate(avg_confidence.values):
    plt.text(val + 0.005, i, f'{val:.2%}', va='center', fontsize=10)
plt.title('직무 카테고리별 평균 분류 신뢰도', fontsize=15, fontweight='bold')
plt.xlabel('평균 Confidence Score', fontsize=12)
plt.xlim(0, 1.05)
plt.tight_layout()
plt.show()

print('=' * 50)
print('📊 최종 결과 요약')
print('=' * 50)
print(f'분석 공고 수: {len(df)}개')
print(f'분류된 카테고리 수: {df["predicted_category"].nunique()}개')
print(f'평균 신뢰도: {df["confidence_score"].mean():.2%}')
print(f'가장 많은 직무: {category_counts.idxmax()} ({category_counts.max()}개)')
print(f'가장 적은 직무: {category_counts.idxmin()} ({category_counts.min()}개)')