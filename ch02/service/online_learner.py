"""
service/online_learner.py
온라인 학습(Online Learning) 모듈 — partial_fit() 활용

2장 나이브 베이즈 — 스팸 분류 시스템
실행: python service/online_learner.py
"""

import sys
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.metrics import accuracy_score, f1_score
from model.text_preprocessor import preprocess_text

MODEL_DIR   = Path("model/saved")
ONLINE_PATH = MODEL_DIR / "online_mnb.joblib"
CLASSES     = [0, 1]   # 0=ham, 1=spam

# ── HashingVectorizer: 어휘집 없이 고정 크기 벡터 생성
vectorizer = HashingVectorizer(
    n_features=2 ** 18,       # 262,144 해시 버킷
    alternate_sign=False,     # MultinomialNB는 음수 불가
    ngram_range=(1, 2),
    norm=None,                # 카운트 그대로 유지
)

online_clf = MultinomialNB(alpha=0.1)
_is_fitted  = False


def update_model(new_texts: list, new_labels: list) -> None:
    """
    새로운 배치 데이터로 모델을 점진적으로 업데이트합니다.

    Args:
        new_texts:  전처리된 텍스트 리스트
        new_labels: 레이블 리스트 (0=ham, 1=spam)
    """
    global _is_fitted
    X_new = vectorizer.transform(new_texts)
    online_clf.partial_fit(X_new, new_labels, classes=CLASSES)
    _is_fitted = True
    print(f"  [온라인 학습] {len(new_texts)}건 추가 학습 완료")


def predict_online(texts: list) -> list:
    """
    온라인 모델로 예측합니다.

    Returns:
        [{"pred": int, "spam_prob": float, "ham_prob": float}, ...]
    """
    if not _is_fitted:
        raise RuntimeError("모델이 아직 학습되지 않았습니다. update_model()을 먼저 호출하세요.")
    X    = vectorizer.transform(texts)
    preds   = online_clf.predict(X)
    probas  = online_clf.predict_proba(X)
    return [
        {"pred": int(p), "spam_prob": float(pr[1]), "ham_prob": float(pr[0])}
        for p, pr in zip(preds, probas)
    ]


def save_online_model() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(online_clf, ONLINE_PATH, compress=3)
    print(f"  온라인 모델 저장: {ONLINE_PATH}")


def load_online_model() -> None:
    global _is_fitted
    if ONLINE_PATH.exists():
        loaded = joblib.load(ONLINE_PATH)
        online_clf.__dict__.update(loaded.__dict__)
        _is_fitted = True
        print(f"  온라인 모델 로드: {ONLINE_PATH}")
    else:
        print("  저장된 온라인 모델이 없습니다. 새로 학습을 시작합니다.")


if __name__ == "__main__":
    data_path = Path("data/raw/sms_spam.csv")

    print("=" * 55)
    print("  온라인 학습(partial_fit) 데모")
    print("=" * 55)

    if data_path.exists():
        df = pd.read_csv(data_path, encoding="latin-1",
                         usecols=[0, 1], names=["label", "text"], skiprows=1)
    else:
        # 데모 데이터
        texts_spam = ["Win free prize now!", "Claim your reward!", "FREE money today!"] * 100
        texts_ham  = ["Hello friend", "See you tomorrow", "Dinner at 7pm"] * 200
        df = pd.DataFrame({
            "label": ["spam"] * len(texts_spam) + ["ham"] * len(texts_ham),
            "text":  texts_spam + texts_ham,
        }).sample(frac=1, random_state=42)

    df["label_enc"]  = (df["label"] == "spam").astype(int)
    df["text_clean"] = df["text"].apply(preprocess_text)

    X_all = df["text_clean"].tolist()
    y_all = df["label_enc"].tolist()

    # 배치 단위 초기 학습
    BATCH = 200
    print(f"\n  배치 크기: {BATCH}건씩 학습")
    for start in range(0, len(X_all), BATCH):
        batch_X = X_all[start:start + BATCH]
        batch_y = y_all[start:start + BATCH]
        update_model(batch_X, batch_y)

    save_online_model()

    # 예측 테스트
    test = [
        preprocess_text("FREE iPhone! Call now to claim your prize!"),
        preprocess_text("Can we meet for coffee tomorrow morning?"),
    ]
    results = predict_online(test)
    for t, r in zip(test, results):
        label = "스팸" if r["pred"] == 1 else "정상"
        print(f"\n  [{label}] 스팸확률={r['spam_prob']:.4f}  |  {t[:50]}")
