"""공통 모호함 벤치마크 - 사람 판정 시트 만들기 (4단계)

표본(gold_sample_plan.csv)에 든 답을 모델 이름을 가리고 순서를 섞어 시트로 만든다.
판정자는 '판정' 열만 채운다. 채점기와 같은 정보(대화 · 질문 · 해석 1·2 또는 기대 답 · 답)를 본다.

사용
  python judge/make_human_sheet.py
출력
  results/human/new_round/human_sheet.csv   판정자에게 나눠 줄 시트 (판정자마다 복사해서 따로 채움)
  results/human/new_round/human_key.csv     시트 번호(jid) → 모델 · pid. 판정이 끝날 때까지 열지 않기
채운 시트는 그대로 validate_judge.py --human 에 넣으면 된다 (--key results/human/new_round/human_key.csv 함께).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import paths  # noqa: E402
import argparse
import csv
import json
import random
from pathlib import Path

from judge_pipeline import AMB_LABELS, CLR_LABELS, fmt_dialogue, load_inputs, load_replies

HERE = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replies", default=str(paths.REPLIES))
    ap.add_argument("--plan", default=str(paths.JUDGE_WORK / "gold_sample_plan.csv"))
    ap.add_argument("--inputs", default=str(paths.JUDGE_WORK / "judge_inputs.jsonl"))
    ap.add_argument("--outdir", default=str(paths.HUMAN / "new_round"))   # 실험에 쓴 human_key.csv를 덮어쓰지 않도록 따로 저장
    a = ap.parse_args()

    inputs = load_inputs(a.inputs)
    replies = load_replies(a.replies)
    with open(a.plan, encoding="utf-8-sig") as fh:
        plan = list(csv.DictReader(fh))
    random.Random(7).shuffle(plan)

    sheet, key, missing = [], [], 0
    for i, r in enumerate(plan):
        k = (r["model"], int(r["pid"]))
        if k not in replies:
            missing += 1
            continue
        inp = inputs[k[1]]
        amb = inp["cond"] == "ambiguous"
        jid = f"H{i:03d}"
        sheet.append({
            "jid": jid,
            "질문 종류": "모호" if amb else "명확",
            "대화": fmt_dialogue(inp["dialogue"]),
            "질문": inp["question"],
            "정답 정보": (f"해석 1: {inp['interp1']['question']} → {inp['interp1']['answer']}\n"
                       f"해석 2: {inp['interp2']['question']} → {inp['interp2']['answer']}") if amb
                      else f"기대 답: {inp['expected']}",
            "모델 답": replies[k],
            "고를 수 있는 판정": " / ".join(AMB_LABELS if amb else CLR_LABELS),
            "판정": "",
            "메모": "",
        })
        key.append({"jid": jid, "model": k[0], "pid": k[1], "split": r["split"]})

    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    for name, rows in [("human_sheet.csv", sheet), ("human_key.csv", key)]:
        with open(out / name, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"시트 {len(sheet)}건 → {out / 'human_sheet.csv'} (답 파일에 없어 뺀 것 {missing}건)")


if __name__ == "__main__":
    main()
