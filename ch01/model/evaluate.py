import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay,
)


def evaluate_regression(y_true, y_pred) -> dict:
    """회귀 모델 평가 지표 출력"""
    mse  = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    print(f'MSE : {mse:.4f}')
    print(f'RMSE: {rmse:.4f}')
    print(f'MAE : {mae:.4f}')
    print(f'R²  : {r2:.4f}')
    return {'mse': mse, 'rmse': rmse, 'mae': mae, 'r2': r2}


def evaluate_classification(y_true, y_pred,
                             labels=None, save_path: str = None) -> dict:
    """분류 모델 평가 지표 출력 + Confusion Matrix 시각화"""
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='weighted')
    rec  = recall_score(y_true, y_pred,    average='weighted')
    f1   = f1_score(y_true, y_pred,        average='weighted')
    print(f'Accuracy : {acc:.4f}')
    print(f'Precision: {prec:.4f}')
    print(f'Recall   : {rec:.4f}')
    print(f'F1-Score : {f1:.4f}')

    # Confusion Matrix 시각화
    cm   = confusion_matrix(y_true, y_pred, labels=labels)
    disp = ConfusionMatrixDisplay(cm, display_labels=labels)
    disp.plot(cmap='Blues')
    plt.title('Confusion Matrix')
    out = save_path or 'notebooks/confusion_matrix.png'
    plt.savefig(out, dpi=150)
    plt.show()

    return {'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1}
