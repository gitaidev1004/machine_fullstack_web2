"""
model/text_preprocessor.py
텍스트 전처리 파이프라인 모듈

2장 나이브 베이즈 — 스팸 분류 시스템
"""

import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# NLTK 리소스 자동 다운로드 (최초 1회)
try:
    stopwords.words("english")
except LookupError:
    nltk.download("stopwords", quiet=True)
    nltk.download("punkt", quiet=True)

_stop_words = set(stopwords.words("english"))
_stemmer = PorterStemmer()


def preprocess_text(text: str) -> str:
    """
    텍스트 전처리 파이프라인

    단계:
        1. 소문자 변환
        2. URL 제거 → 'url' 토큰으로 대체
        3. 이메일 주소 제거 → 'email' 토큰으로 대체
        4. 전화번호 패턴 제거 → 'phone' 토큰으로 대체
        5. 특수문자·숫자 제거
        6. 다중 공백 정리
        7. 토큰화 + 불용어 제거 + 어간 추출

    Args:
        text: 원본 메시지 문자열

    Returns:
        전처리된 문자열
    """
    if not isinstance(text, str):
        return ""

    # 1. 소문자 변환
    text = text.lower()

    # 2. URL 제거
    text = re.sub(r"http\S+|www\.\S+", " url ", text)

    # 3. 이메일 주소 제거
    text = re.sub(r"\S+@\S+", " email ", text)

    # 4. 전화번호 패턴 제거 (다양한 형식)
    text = re.sub(r"\b\d{3}[-.\s]?\d{3,4}[-.\s]?\d{4}\b", " phone ", text)
    text = re.sub(r"\b\d{10,11}\b", " phone ", text)

    # 5. 특수문자·숫자 제거 (영문자와 공백만 남김)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)

    # 6. 다중 공백 정리
    text = re.sub(r"\s+", " ", text).strip()

    # 7. 토큰화 + 불용어 제거 + 어간 추출 (길이 2 이하 토큰 제거)
    tokens = [
        _stemmer.stem(word)
        for word in text.split()
        if word not in _stop_words and len(word) > 2
    ]

    return " ".join(tokens)


# ── 테스트 실행
if __name__ == "__main__":
    test_cases = [
        "CONGRATULATIONS! You won a FREE iPhone! Call 010-1234-5678 NOW!",
        "Hi mom, I will be home for dinner tonight at 7pm.",
        "URGENT: Click http://win-prize.com to claim your $1000 reward!",
        "Meeting tomorrow at 9am, don't forget the report.",
        "FREE ENTRY: Text WIN to 87121 to receive your prize!!!",
    ]

    print("=" * 65)
    print("  텍스트 전처리 테스트")
    print("=" * 65)
    for i, text in enumerate(test_cases, 1):
        result = preprocess_text(text)
        print(f"\n[{i}] 원본:   {text}")
        print(f"    결과:   {result}")
    print("=" * 65)
