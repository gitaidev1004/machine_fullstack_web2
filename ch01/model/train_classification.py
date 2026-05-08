import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# 모델 생성 및 학습
clf = LogisticRegression(max_iter=1000, random_state=42)
# clf.fit(X_train_s, y_train)

# 예측 (클래스 레이블)
# y_pred_class = clf.predict(X_test_s)

# 확률 예측 (각 클래스에 속할 확률)
# y_prob = clf.predict_proba(X_test_s)

# 성능 평가
# acc = accuracy_score(y_test, y_pred_class)
# print(f'Accuracy: {acc:.4f}')
# print(classification_report(y_test, y_pred_class))

if __name__ == '__main__':
    # 간단한 더미 데이터로 동작 확인
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    X, y = make_classification(n_samples=300, n_features=5,
                                random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_train_s, y_train)

    y_pred_class = clf.predict(X_test_s)
    y_prob       = clf.predict_proba(X_test_s)

    acc = accuracy_score(y_test, y_pred_class)
    print(f'Accuracy: {acc:.4f}')
    print(classification_report(y_test, y_pred_class))
