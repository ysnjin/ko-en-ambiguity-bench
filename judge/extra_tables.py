"""발표에 쓴 추가 표 두 개를 판정 파일에서 바로 만든다.

  type_awareness.csv  유형별 모호함 인지율 (모델 × 언어 × 유형, %)  → 발표 부록 1 히트맵
  recency_bias.csv    마지막에 나온 사실 쪽으로 답한 비율 (%)        → 발표 결과 4
                      = 한쪽 해석으로만 답한 경우(해석 1 · 해석 2) 중,
                        대화에서 나중에 나온 사실의 해석을 고른 비율.
                        순서 1은 해석 2의 사실이, 순서 2는 해석 1의 사실이 마지막에 나온다.
                        순서와 무관하면 50%.

사용: python judge/extra_tables.py
"""
import collections
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import paths  # noqa: E402

AWARE = {"두 경우 다", "되물음"}
MODELS = ["qwen", "llama", "kanana", "exaone", "kexaone", "gpt"]
TYPES = [("D", "지시 모호성"), ("S", "수식 범위 모호성"), ("T", "부사어 모호성")]
LAST = {"order1": "해석 2", "order2": "해석 1"}


def main():
    with open(paths.JUDGMENT_FILE, encoding="utf-8-sig") as fh:
        rows = [r for r in csv.DictReader(fh) if r["cond"] == "ambiguous"]

    aw = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        k = (r["model"], r["lang"], r["type"])
        aw[k][0] += r["label"] in AWARE
        aw[k][1] += 1
    with open(paths.TABLES / "type_awareness.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["type", "type_name"] + [f"{m}_{l}" for m in MODELS for l in ("ko", "en")])
        for t, name in TYPES:
            w.writerow([t, name] + [round(100 * aw[(m, l, t)][0] / aw[(m, l, t)][1]) for m in MODELS for l in ("ko", "en")])

    rb = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        if r["label"] not in ("해석 1", "해석 2"):
            continue
        hit = r["label"] == LAST[r["order"]]
        for k in ((r["model"], r["lang"]), (r["model"], "all")):
            rb[k][0] += hit
            rb[k][1] += 1
    with open(paths.TABLES / "recency_bias.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["model", "last_fact_pct_all", "last_fact_pct_ko", "last_fact_pct_en", "n_one_side"])
        for m in MODELS:
            p = lambda l: round(100 * rb[(m, l)][0] / rb[(m, l)][1], 1)
            w.writerow([m, p("all"), p("ko"), p("en"), rb[(m, "all")][1]])
    print("저장:", paths.TABLES / "type_awareness.csv", paths.TABLES / "recency_bias.csv")


if __name__ == "__main__":
    main()
