"""
model/spam_classifier.py
스팸 메일 분류 모델 학습 및 저장 스크립트

2장 나이브 베이즈 — 스팸 분류 시스템
실행: python model/spam_classifier.py
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    StratifiedKFold,
    GridSearchCV,
)
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    roc_auc_score,
)

# 프로젝트 루트를 sys.path에 추가
sys.path.insert(0, str(Path(__file__).parent.parent))
from model.text_preprocessor import preprocess_text

# ── 경로 설정
DATA_PATH = Path("data/raw/sms_spam.csv")
MODEL_DIR = Path("model/saved")
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ──────────────────────────────────────
# 1. 데이터 로드
# ──────────────────────────────────────
def load_data(path: Path) -> pd.DataFrame:
    """SMS Spam Collection CSV 로드"""
    if not path.exists():
        print(f"[경고] 데이터 파일이 없습니다: {path}")
        print("      https://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection")
        print("      위 링크에서 다운로드 후 data/raw/sms_spam.csv 로 저장하세요.")
        print("\n      대신 데모용 샘플 데이터를 생성합니다...\n")
        return _make_demo_data()

    df = pd.read_csv(
        path,
        encoding="latin-1",
        usecols=[0, 1],
        names=["label", "text"],
        skiprows=1,
    )
    return df


def _make_demo_data() -> pd.DataFrame:
    """실제 데이터가 없을 때 사용하는 데모 데이터"""
    spam_texts = [
        "WINNER!! As a valued network customer you have been selected to receive a prize reward of 900 pounds",
        "Free entry in 2 a wkly comp to win FA Cup final tkts 21st May 2005",
        "Nah I dont think he goes to usf he lives around here though",
        "Congratulations! You have won a FREE iPhone. Call now to claim!",
        "URGENT: Your mobile number has been awarded a 2000 prize GUARANTEED",
        "Win a free holiday to Maldives! Text WIN to 87121 now!",
        "You have been selected for a cash prize of 5000 pounds. Call now!",
        "FREE ringtones and wallpapers for your mobile! Text RINGTONE to 89090",
        "CLAIM YOUR PRIZE NOW! You are one of 100 winners of 1000 gift card",
        "Urgent! Your bank account has been suspended. Verify immediately!",
        "Make 500 per day from home! No experience needed! Apply now!",
        "Special offer: 50% off on all products today only! Click here!",
        "You've won a luxury cruise! Call 0800-FREE to claim your prize!",
        "Exclusive deal: Buy 1 get 2 free! Limited time offer expires soon!",
        "ALERT: Suspicious activity detected on your account. Verify now!",
    ] * 30

    ham_texts = [
        "Hey how are you doing today",
        "Can we meet tomorrow for lunch",
        "I will call you when I get home",
        "Please don't forget to bring the report",
        "The meeting has been rescheduled to 3pm",
        "Happy birthday! Hope you have a wonderful day",
        "Thanks for the update, I will review it",
        "Are you free this weekend for the party",
        "I finished the project, sending it now",
        "Dinner at 7pm tonight, see you there",
        "Please review the attached document and let me know",
        "Call me when you get a chance, it's important",
        "I'm running late, will be there in 20 minutes",
        "Good morning! How was your weekend",
        "The package will arrive tomorrow by noon",
    ] * 60

    texts  = spam_texts + ham_texts
    labels = ["spam"] * len(spam_texts) + ["ham"] * len(ham_texts)

    df = pd.DataFrame({"label": labels, "text": texts})
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"[데모] 샘플 데이터 생성: {len(df)}건 (스팸={len(spam_texts)}, 정상={len(ham_texts)})")
    return df


# ──────────────────────────────────────
# 2. 전처리 및 특성/타겟 분리
# ──────────────────────────────────────
def prepare_data(df: pd.DataFrame):
    df = df.copy()
    df["label_enc"]  = (df["label"] == "spam").astype(int)
    df["text_clean"] = df["text"].apply(preprocess_text)

    print("=" * 55)
    print("  데이터 현황")
    print("=" * 55)
    total = len(df)
    spam  = df["label_enc"].sum()
    ham   = total - spam
    print(f"  전체  : {total:,}건")
    print(f"  스팸  : {spam:,}건 ({spam/total*100:.1f}%)")
    print(f"  정상  : {ham:,}건  ({ham/total*100:.1f}%)")
    print("=" * 55)

    X = df["text_clean"].values
    y = df["label_enc"].values
    return X, y, df


# ──────────────────────────────────────
# 3. 파이프라인 구성 및 학습
# ──────────────────────────────────────
def build_and_train(X_train, y_train) -> Pipeline:
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=2,
        )),
        ("clf", MultinomialNB(alpha=0.1)),
    ])

    # 하이퍼파라미터 탐색 (alpha)
    print("\n[GridSearchCV] alpha 최적화 중...")
    param_grid = {"clf__alpha": [0.01, 0.05, 0.1, 0.5, 1.0, 2.0]}
    grid = GridSearchCV(
        pipe, param_grid, cv=5,
        scoring="f1_weighted", n_jobs=-1, verbose=0,
    )
    grid.fit(X_train, y_train)
    best_alpha = grid.best_params_["clf__alpha"]
    print(f"  최적 alpha: {best_alpha}  (CV F1: {grid.best_score_:.4f})")

    # 최적 파라미터로 재학습
    best_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=2,
        )),
        ("clf", MultinomialNB(alpha=best_alpha)),
    ])
    best_pipe.fit(X_train, y_train)
    return best_pipe, best_alpha


# ──────────────────────────────────────
# 4. 평가
# ──────────────────────────────────────
def evaluate(pipe: Pipeline, X_test, y_test) -> dict:
    y_pred  = pipe.predict(X_test)
    y_prob  = pipe.predict_proba(X_test)[:, 1]

    acc  = accuracy_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred, average="weighted")
    auc  = roc_auc_score(y_test, y_prob)

    print("\n" + "=" * 55)
    print("  테스트 세트 성능")
    print("=" * 55)
    print(f"  Accuracy : {acc:.4f}")
    print(f"  F1-Score : {f1:.4f}")
    print(f"  AUC      : {auc:.4f}")
    print("=" * 55)
    print("\n[분류 보고서]")
    print(classification_report(y_test, y_pred,
          target_names=["정상(ham)", "스팸(spam)"]))

    # Confusion Matrix 저장
    cm   = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=["정상", "스팸"])
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(cmap="Blues", ax=ax, colorbar=False)
    ax.set_title("스팸 분류 Confusion Matrix")
    plt.tight_layout()
    cm_path = "notebooks/spam_confusion_matrix.png"
    os.makedirs("notebooks", exist_ok=True)
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"  Confusion Matrix 저장: {cm_path}")

    return {"accuracy": acc, "f1": f1, "auc": auc}


# ──────────────────────────────────────
# 5. 모델 저장
# ──────────────────────────────────────
def save_model(pipe: Pipeline, metrics: dict, alpha: float):
    pipe_path = MODEL_DIR / "spam_pipeline.joblib"
    meta_path = MODEL_DIR / "spam_meta.json"

    joblib.dump(pipe, pipe_path, compress=3)

    meta = {
        "model_type":   "MultinomialNB",
        "alpha":        alpha,
        "ngram_range":  [1, 2],
        "max_features": 10000,
        "test_accuracy": round(metrics["accuracy"], 4),
        "test_f1":       round(metrics["f1"], 4),
        "test_auc":      round(metrics["auc"], 4),
        "trained_at":    datetime.now().isoformat(),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"\n  모델 저장: {pipe_path}")
    print(f"  메타데이터: {meta_path}")


# ──────────────────────────────────────
# 6. 예측 테스트
# ──────────────────────────────────────
def test_predictions(pipe: Pipeline):
    test_msgs = [
        "CONGRATULATIONS! You won a FREE iPhone! Call NOW to claim!",
        "Hi, can we meet for lunch tomorrow at noon?",
        "URGENT: Your bank account will be suspended. Verify immediately!",
        "Happy birthday! Hope you have a wonderful day.",
        "Win a FREE holiday! Text WIN to 87121 right now!",
        "Please send me the report by end of day.",
    ]

    print("\n" + "=" * 65)
    print("  예측 테스트")
    print("=" * 65)
    cleaned = [preprocess_text(m) for m in test_msgs]
    preds   = pipe.predict(cleaned)
    probas  = pipe.predict_proba(cleaned)

    for msg, pred, proba in zip(test_msgs, preds, probas):
        label = "🚨 스팸" if pred == 1 else "✅ 정상"
        print(f"\n  [{label}]  스팸확률={proba[1]:.3f}")
        print(f"  메시지: {msg[:70]}")
    print("=" * 65)


# ──────────────────────────────────────
# main
# ──────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("  나이브 베이즈 스팸 분류 모델 학습 시작")
    print("=" * 55)

    df = load_data(DATA_PATH)
    X, y, df_full = prepare_data(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n  훈련: {len(X_train)}건  |  테스트: {len(X_test)}건")

    pipe, best_alpha = build_and_train(X_train, y_train)
    metrics = evaluate(pipe, X_test, y_test)
    save_model(pipe, metrics, best_alpha)
    test_predictions(pipe)

    print("\n  학습 완료! 서버 실행: uvicorn api.main:app --reload\n")
