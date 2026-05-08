# ============================================================
# Feature Importance 시각화: app/services/viz_service.py
# ============================================================
import io, base64
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def generate_feature_importance_chart(feature_names: list,
                                       importances: list,
                                       top_n: int = 15) -> str:
    """Feature Importance 다크 테마 수평 바차트 → Base64 PNG 반환"""
    pairs = sorted(zip(feature_names, importances),
                   key=lambda x: x[1], reverse=True)[:top_n]
    names, imps = zip(*pairs)

    fig, ax = plt.subplots(figsize=(9, 6))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#1a1a2e")

    colors = [plt.cm.YlOrRd(i / top_n) for i in range(top_n, 0, -1)]
    ax.barh(range(top_n), imps[::-1], color=colors, edgecolor="none", height=0.7)
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(names[::-1], fontsize=9, color="white")
    ax.set_xlabel("특성 중요도", color="white", fontsize=10)
    ax.set_title(f"LightGBM Feature Importance — TOP {top_n}",
                 color="#FF6D00", fontsize=11, fontweight="bold")
    ax.tick_params(colors="white")
    for spine in ["bottom","left"]:
        ax.spines[spine].set_color("#444")
    for spine in ["top","right"]:
        ax.spines[spine].set_visible(False)
    ax.grid(True, alpha=0.2, axis="x", color="white")

    for bar, imp in zip(ax.patches, imps[::-1]):
        ax.text(bar.get_width() + 0.0005, bar.get_y() + bar.get_height()/2,
                f"{imp:.4f}", va="center", color="white", fontsize=7)

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=120, bbox_inches="tight",
                facecolor="#1a1a2e")
    plt.close(fig)
    buf.seek(0)
    return "data:image/png;base64," + base64.b64encode(buf.read()).decode()
