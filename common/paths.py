"""저장소 안의 경로를 한곳에서 관리한다. 모든 경로는 저장소 폴더 기준이다.

로컬에서든 코랩에서든 저장소 폴더(git clone 또는 zip을 푼 폴더)만 있으면 그대로 돈다.
구글 드라이브를 마운트하지 않는다.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"
ITEMS = DATA / "items.jsonl"          # 90문항 (팀 검증본)
PROMPTS = DATA / "prompts.jsonl"      # 프롬프트 1,080개

RESULTS = ROOT / "results"
REPLIES = RESULTS / "replies"         # 모델별 답: replies_<모델>.csv
JUDGMENTS = RESULTS / "judgments"     # 판독기 판정
JUDGE_WORK = RESULTS / "judge_work"   # 판독기 입력, 사람 판정 표본 계획
HUMAN = RESULTS / "human"             # 사람 판정(판정자 A·B), 합의본, 일치도
TABLES = RESULTS / "tables"           # 결과표

JUDGE_PROMPTS = ROOT / "judge" / "prompts"
JUDGMENT_FILE = JUDGMENTS / "judgments_claude-sonnet-5-5.csv"

for _d in (REPLIES, JUDGMENTS, JUDGE_WORK, HUMAN, TABLES):
    _d.mkdir(parents=True, exist_ok=True)
