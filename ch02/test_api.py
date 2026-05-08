"""
test_api.py
FastAPI 서비스 통합 테스트 스크립트

실행 전: uvicorn api.main:app --reload --port 8000
실행: python test_api.py
"""

import json
import sys
import time

try:
    import requests
except ImportError:
    print("requests 라이브러리가 필요합니다: pip install requests")
    sys.exit(1)

BASE_URL = "http://localhost:8000"


def separator(title: str):
    print("\n" + "=" * 55)
    print(f"  {title}")
    print("=" * 55)


def check_server():
    """서버 연결 확인"""
    try:
        r = requests.get(f"{BASE_URL}/api/v1/health", timeout=3)
        data = r.json()
        print(f"서버 상태: {data['status']}")
        print(f"모델 로드: {'✅' if data['model_loaded'] else '❌'}")
        return data["model_loaded"]
    except requests.exceptions.ConnectionError:
        print("❌ 서버에 연결할 수 없습니다.")
        print("   uvicorn api.main:app --reload --port 8000 을 먼저 실행하세요.")
        return False


# ──────────────────────────────────────
# 1. 서비스 상태 확인
# ──────────────────────────────────────
separator("1. 서비스 상태 확인")
if not check_server():
    sys.exit(1)

# ──────────────────────────────────────
# 2. 단일 메시지 분류 테스트
# ──────────────────────────────────────
separator("2. 단일 메시지 분류 (/api/v1/predict)")

test_cases = [
    {"text": "CONGRATULATIONS! You won a FREE iPhone! Call 010-0000-0000 NOW!", "expected": "spam"},
    {"text": "Hi mom, I will be home for dinner tonight at 7pm.",               "expected": "ham"},
    {"text": "URGENT: Your bank account has been suspended. Verify immediately!", "expected": "spam"},
    {"text": "Can we reschedule our meeting to Thursday afternoon?",             "expected": "ham"},
    {"text": "Win a FREE holiday to Maldives! Text WIN to 87121 NOW!",           "expected": "spam"},
    {"text": "Please review the attached document and send feedback by EOD.",    "expected": "ham"},
]

correct = 0
for i, case in enumerate(test_cases, 1):
    resp = requests.post(
        f"{BASE_URL}/api/v1/predict",
        json={"text": case["text"], "source": "test"},
    )
    if resp.status_code != 200:
        print(f"[{i}] HTTP 오류: {resp.status_code}")
        continue

    d     = resp.json()
    label = "🚨 스팸" if d["is_spam"] else "✅ 정상"
    match = "✓" if d["prediction"] == case["expected"] else "✗"
    if d["prediction"] == case["expected"]:
        correct += 1

    print(f"\n  [{match}] {label}  (확률: {d['spam_prob']:.4f}, 신뢰도: {d['confidence']})")
    print(f"     메시지: {case['text'][:65]}...")
    print(f"     log_id: {d['log_id']}")

print(f"\n  정확도: {correct}/{len(test_cases)} ({correct/len(test_cases)*100:.0f}%)")

# ──────────────────────────────────────
# 3. 배치 분류 테스트
# ──────────────────────────────────────
separator("3. 배치 분류 (/api/v1/predict/batch)")

batch_texts = [
    "FREE entry to win 500 pounds! Text WIN to 87121",
    "Hey, are you free this weekend for hiking?",
    "CLAIM YOUR PRIZE NOW! Limited offer expires tonight!",
    "The package will arrive tomorrow morning.",
    "You have been selected for a special cash reward!",
    "Mom, I will call you after work. Love you.",
]

resp = requests.post(
    f"{BASE_URL}/api/v1/predict/batch",
    json={"texts": batch_texts, "source": "test_batch"},
)
if resp.status_code == 200:
    data = resp.json()
    print(f"\n  총 {data['total']}건: 스팸 {data['spam_count']}건 / 정상 {data['ham_count']}건")
    print(f"\n  {'분류':7s}  {'확률':6s}  {'메시지'}")
    print("  " + "-" * 65)
    for r in data["results"]:
        label = "🚨 스팸" if r["is_spam"] else "✅ 정상"
        print(f"  {label}  {r['spam_prob']:.4f}  {r['text'][:50]}")
else:
    print(f"  HTTP 오류: {resp.status_code} — {resp.text}")

# ──────────────────────────────────────
# 4. 피드백 제출 테스트
# ──────────────────────────────────────
separator("4. 피드백 제출 (/api/v1/predict/{log_id}/feedback)")

# 첫 번째 예측의 log_id 사용
try:
    first_resp = requests.post(
        f"{BASE_URL}/api/v1/predict",
        json={"text": "Test message for feedback", "source": "test"},
    ).json()
    log_id = first_resp["log_id"]

    for fb in ["정답", "오답"]:
        resp = requests.patch(
            f"{BASE_URL}/api/v1/predict/{log_id}/feedback",
            json={"feedback": fb},
        )
        if resp.status_code == 200:
            d = resp.json()
            print(f"\n  log_id={log_id}  피드백='{fb}'  →  {d['message']}")
        else:
            print(f"  피드백 오류: {resp.status_code}")
except Exception as e:
    print(f"  피드백 테스트 오류: {e}")

# ──────────────────────────────────────
# 5. 통계 조회 테스트
# ──────────────────────────────────────
separator("5. 통계 조회 (/api/v1/stats)")

resp = requests.get(f"{BASE_URL}/api/v1/stats")
if resp.status_code == 200:
    stats   = resp.json()
    overall = stats.get("overall", {})
    print(f"\n  전체 메시지: {overall.get('total_messages', 'N/A')}건")
    print(f"  스팸 건수:   {overall.get('spam_count', 'N/A')}건")
    print(f"  스팸 비율:   {overall.get('spam_rate_pct', 'N/A')}%")
    print(f"  평균 스팸확률: {overall.get('avg_spam_prob', 'N/A')}")

    daily = stats.get("daily", [])
    if daily:
        print(f"\n  [일별 통계 — 최근 {min(3, len(daily))}일]")
        for d in daily[:3]:
            print(f"    {d.get('log_date')}: 총 {d.get('total_messages')}건 / "
                  f"스팸 {d.get('spam_rate_pct')}%")
else:
    print(f"  HTTP 오류: {resp.status_code}")

# ──────────────────────────────────────
# 6. 모니터링 테스트
# ──────────────────────────────────────
separator("6. 성능 모니터링 (/api/v1/monitor/performance)")

resp = requests.get(f"{BASE_URL}/api/v1/monitor/performance")
if resp.status_code == 200:
    perf = resp.json()
    print(f"\n  기간: {perf['period']}")
    print(f"  피드백 건수: {perf['feedback_count']}건")
    print(f"  추정 정확도: {perf['estimated_accuracy']}%")
    print(f"  권장 사항:   {perf['recommendation']}")
else:
    print(f"  HTTP 오류: {resp.status_code}")

# ──────────────────────────────────────
# 7. 드리프트 감지 테스트
# ──────────────────────────────────────
separator("7. 드리프트 감지 (/api/v1/monitor/drift)")

resp = requests.get(f"{BASE_URL}/api/v1/monitor/drift")
if resp.status_code == 200:
    drift = resp.json()
    print(f"\n  드리프트 감지: {'⚠️ 예' if drift['drift_detected'] else '✅ 아니오'}")
    print(f"  메시지: {drift['message']}")
else:
    print(f"  HTTP 오류: {resp.status_code}")

# ──────────────────────────────────────
# 완료
# ──────────────────────────────────────
separator("✅ 테스트 완료")
print(f"\n  Swagger UI: {BASE_URL}/docs")
print(f"  웹 UI:      {BASE_URL}/\n")
