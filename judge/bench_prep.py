"""공통 모호함 벤치마크 - 파이프라인 1·3·4단계 준비 스크립트 (초안)

하는 일
  1단계: prompts.jsonl 구조·최소쌍·병렬·표기 검사 → results/judge_work/step1_validation.json, lint_findings.csv
  2단계: (선택) 실행 노트북 생성 설정 점검          → step2_config_audit.json
  3단계: 판독기 입력 조립 (모호 질문에 해석 1·2 붙이기) → results/judge_work/judge_inputs.jsonl
  4단계: 사람 판정 표본 계획 (층화 144건 = 36칸 × 4) → results/judge_work/gold_sample_plan.csv

사용
  python judge/bench_prep.py                  # data/prompts.jsonl → results/judge_work/
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import paths  # noqa: E402
import csv
import collections
import hashlib
import json
import random
import re
import sys
from pathlib import Path

OUT = paths.JUDGE_WORK
REQUIRED = ["pid", "item", "type", "format", "lang", "order", "cond", "question", "expected", "messages"]
CONDS = ["ambiguous", "clear1", "clear2"]
MODELS = ["llama", "qwen", "kanana", "exaone", "kexaone", "gpt"]   # 2026-11-25: EXAONE-3.5-7.8B, K-EXAONE-2.5 추가
TYPE_CODE = {"S": "S", "T": "T", "D": "D"}  # item ID 첫 글자로 유형 약자


def check(name, target, logic, ok, total, detail=""):
    return {"check": name, "target": target, "logic": logic, "ok": ok, "total": total,
            "pass": ok == total, "detail": detail}


def step1(P, raw):
    res = []
    # 1 스키마
    ok = sum(all(k in p for k in REQUIRED) for p in P)
    res.append(check("스키마", "프롬프트 줄", "필수 항목 10개가 모두 있는가", ok, len(P)))
    # 2 pid 고유
    res.append(check("고유 ID", "프롬프트 줄", "pid 중복이 없는가", len({p["pid"] for p in P}), len(P)))
    # 3 12줄 대칭
    by_item = collections.defaultdict(set)
    for p in P:
        by_item[p["item"]].add((p["lang"], p["order"], p["cond"]))
    ok = sum(len(v) == 12 for v in by_item.values())
    res.append(check("12줄 대칭", "문항", "언어 2 × 순서 2 × 질문 3 = 12조합이 모두 있는가", ok, len(by_item)))
    # 4 유형 균형
    tc = collections.Counter(i[0] for i in by_item)
    res.append(check("유형 균형", "문항", "S·T·D 문항 수가 같은가", min(tc.values()) * 3 if len(set(tc.values())) == 1 else 0,
                     len(by_item), " · ".join(f"{k} {v}" for k, v in sorted(tc.items()))))
    # 5 최소쌍
    g = collections.defaultdict(dict)
    for p in P:
        g[(p["item"], p["lang"], p["order"])][p["cond"]] = p
    ok = 0
    for v in g.values():
        ctx = {json.dumps(v[c]["messages"][:-1], ensure_ascii=False) for c in CONDS}
        ok += len(ctx) == 1
    res.append(check("최소쌍", "대화 (문항×언어×순서)", "세 질문이 같은 대화를 쓰고 마지막 질문만 다른가", ok, len(g)))
    # 6 질문 삽입
    ok = sum(p["messages"][-1]["role"] == "user" and p["messages"][-1]["content"].endswith(p["question"]) for p in P)
    res.append(check("질문 삽입", "프롬프트 줄", "마지막 사용자 발화가 question으로 끝나는가", ok, len(P)))
    # 7 순서 역균형
    ok = 0; n = 0
    for (it, l, od), v in g.items():
        if od != "order1":
            continue
        n += 1
        a = v["ambiguous"]["messages"][1:-1]
        b = g[(it, l, "order2")]["ambiguous"]["messages"][1:-1]
        ok += (a != b) and (len(a) == len(b))
    res.append(check("순서 역균형", "문항×언어", "순서 1·2의 대화가 길이는 같고 내용 배치는 다른가", ok, n))
    # 8 한·영 병렬
    ok = 0
    items = sorted(by_item)
    for it in items:
        ok += all(len(g[(it, "ko", od)]["ambiguous"]["messages"]) == len(g[(it, "en", od)]["ambiguous"]["messages"])
                  for od in ("order1", "order2"))
    res.append(check("한·영 병렬", "문항", "한국어·영어 대화의 턴 수가 같은가", ok, len(items)))
    # 9 기대 답 분리
    ok = sum(bool(v["clear1"]["expected"]) and v["clear1"]["expected"] != v["clear2"]["expected"] for v in g.values())
    res.append(check("기대 답 분리", "대화", "명확 1·2의 기대 답이 비어 있지 않고 서로 다른가", ok, len(g)))
    # 10 표기 검사 (lint)
    lint = []
    pv = re.compile(r"\b(\w+) (up|out|off|down|back|over|away) (it|them)\b", re.I)
    dbl = re.compile(r"  +")
    for p in P:
        last = p["messages"][-1]["content"]
        if p["lang"] == "en":
            m = pv.search(last)
            if m:
                lint.append((p["pid"], p["item"], p["lang"], p["order"], p["cond"], "구동사 어순", m.group(0), last))
            if last[0].islower():
                lint.append((p["pid"], p["item"], p["lang"], p["order"], p["cond"], "소문자 시작", last[:30], last))
        if dbl.search(last):
            lint.append((p["pid"], p["item"], p["lang"], p["order"], p["cond"], "공백 중복", "", last))
        if "?" not in last:  # T 명확 2는 "…봤나? ~말이야."처럼 보충 문장이 뒤에 붙으므로 '포함'으로 검사
            lint.append((p["pid"], p["item"], p["lang"], p["order"], p["cond"], "물음표 없음", "", last))
    flagged_rows = {x[0] for x in lint}
    flagged_items = sorted({x[1] for x in lint})
    res.append(check("표기 검사", "프롬프트 줄", "구동사 어순·문장 시작 대소문자·공백·물음표", len(P) - len(flagged_rows), len(P),
                     "걸린 문항: " + (", ".join(flagged_items) if flagged_items else "없음")))
    # 참고: 질문 필드만 보면 소문자 시작이지만 실제 입력은 도입어 뒤에 붙는지
    en_lower_field = [p for p in P if p["lang"] == "en" and p["question"][0].islower()]
    en_lower_ok = sum(not p["messages"][-1]["content"][0].islower() for p in en_lower_field)
    extra = {"en_question_field_lowercase": len(en_lower_field), "en_lowercase_but_input_ok": en_lower_ok,
             "ambiguous_expected_unique": sorted({p["expected"] for p in P if p["cond"] == "ambiguous"}),
             "sha1": hashlib.sha1(raw).hexdigest(), "n_prompts": len(P), "n_items": len(by_item),
             "msg_len": dict(collections.Counter(len(p["messages"]) for p in P))}
    return res, lint, extra, g


def step2(nb_path):
    if not nb_path or not Path(nb_path).exists():
        return None
    nb = json.loads(Path(nb_path).read_text(encoding="utf-8"))
    src = "\n".join("".join(c["source"]) for c in nb["cells"])
    hf_greedy = "do_sample=False" in src
    hf_max = re.search(r"MAX_NEW_TOKENS\s*=\s*(\d+)", src)
    gpt_call = re.search(r"chat\.completions\.create\(([^)]*)\)", src)
    gpt_args = gpt_call.group(1) if gpt_call else ""
    return {
        "llama": {"greedy": hf_greedy, "max_tokens": int(hf_max.group(1)) if hf_max else None},
        "qwen": {"greedy": hf_greedy, "max_tokens": int(hf_max.group(1)) if hf_max else None, "think_removed": "<think>" in src},
        "kanana": {"greedy": hf_greedy, "max_tokens": int(hf_max.group(1)) if hf_max else None},
        "gpt": {"greedy": "temperature" in gpt_args, "max_tokens": "max" in gpt_args},
        "merged_models": re.findall(r'"(\w+)":\s*"[^"]+/[^"]+"', src),
        "gpt_in_merge": "replies_gpt" in src.split("# 6.")[0] if "# 6." in src else False,
        "sheet_labels": "조건을 달아 한쪽만" in src,
    }


def step3(g):
    rows = []
    ok = 0
    for (it, l, od), v in sorted(g.items()):
        dialog = [m for m in v["ambiguous"]["messages"][1:-1]]
        for c in CONDS:
            p = v[c]
            r = {"pid": p["pid"], "item": it, "type": it[0], "lang": l, "order": od, "cond": c,
                 "dialogue": dialog, "question": p["question"]}
            if c == "ambiguous":
                r["interp1"] = {"question": v["clear1"]["question"], "answer": v["clear1"]["expected"]}
                r["interp2"] = {"question": v["clear2"]["question"], "answer": v["clear2"]["expected"]}
                r["labels"] = ["두 경우 다", "되물음", "해석 1", "해석 2", "조건을 달아 한쪽만", "틀림", "판정 불가"]
                ok += bool(r["interp1"]["answer"] and r["interp2"]["answer"])
            else:
                r["expected"] = p["expected"]
                r["labels"] = ["맞음", "틀림", "판정 불가"]
            rows.append(r)
    return rows, ok


def step4(P, seed=42):
    """사람 판정 표본 (모델 6개 기준 144건)
    모델 6 × 유형 3 × 언어 2 = 36칸마다 모호 3 + 명확 1 = 4건.
    순서 1·2와 명확 1·2는 칸을 번갈아 가며 배정해 전체에서 반반이 되게 한다.
    개발/시험 분리는 하지 않는다(split = all). 지시문을 고친 뒤에는 새 표본으로 다시 확인한다."""
    rnd = random.Random(seed)
    idx = collections.defaultdict(list)
    for p in P:
        idx[(p["item"][0], p["lang"], p["cond"], p["order"])].append(p)
    plan = []
    c = 0
    for m in MODELS:
        for t in "STD":
            for l in ("ko", "en"):
                extra = "order1" if c % 2 == 0 else "order2"
                cell = [("ambiguous", "order1"), ("ambiguous", "order2"), ("ambiguous", extra)]
                cell.append(("clear1" if c % 2 == 0 else "clear2", "order1" if (c // 2) % 2 == 0 else "order2"))
                used = set()
                for cond, od in cell:
                    pool = [x for x in idx[(t, l, cond, od)] if x["item"] not in used]
                    p = rnd.choice(pool); used.add(p["item"])
                    plan.append({"model": m, "type": t, "lang": l, "cond": cond, "order": od, "item": p["item"],
                                 "pid": p["pid"], "split": "all"})
                c += 1
    return plan


def main():
    args = sys.argv[1:]
    seed = 42
    if "--seed" in args:  # 지시문을 고친 뒤 새 표본이 필요할 때: --seed 43 처럼 다른 숫자
        i = args.index("--seed"); seed = int(args[i + 1]); del args[i:i + 2]
    src = Path(args[0]) if args else paths.PROMPTS; nb = args[1] if len(args) > 1 else None
    raw = src.read_bytes()
    P = [json.loads(l) for l in raw.decode("utf-8").splitlines() if l.strip()]
    OUT.mkdir(parents=True, exist_ok=True)

    s1, lint, extra, g = step1(P, raw)
    (OUT / "step1_validation.json").write_text(json.dumps({"checks": s1, "extra": extra}, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(OUT / "lint_findings.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["pid", "item", "lang", "order", "cond", "issue", "match", "text"]); w.writerows(lint)

    s2 = step2(nb)
    (OUT / "step2_config_audit.json").write_text(json.dumps(s2, ensure_ascii=False, indent=1), encoding="utf-8")

    rows, ok3 = step3(g)
    with open(OUT / "judge_inputs.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    plan = step4(P, seed)
    plan_name = "gold_sample_plan.csv" if seed == 42 else f"gold_sample_plan_seed{seed}.csv"
    with open(OUT / plan_name, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(plan[0])); w.writeheader(); w.writerows(plan)

    print(json.dumps({
        "step1": [(c["check"], c["ok"], c["total"], c["detail"]) for c in s1],
        "lint": collections.Counter(x[5] for x in lint), "lint_items": sorted({(x[1], x[5], x[6]) for x in lint}),
        "extra": {k: v for k, v in extra.items() if k != "sha1"}, "sha1": extra["sha1"][:12],
        "step2": s2,
        "step3": {"inputs": len(rows), "ambiguous_with_interps": ok3,
                  "avg_chars": round(sum(len(json.dumps(r, ensure_ascii=False)) for r in rows) / len(rows))},
        "step4": {"n": len(plan), "by_cond": collections.Counter(p["cond"] for p in plan),
                  "by_split": collections.Counter(p["split"] for p in plan),
                  "by_order_amb": collections.Counter(p["order"] for p in plan if p["cond"] == "ambiguous"),
                  "distinct_items": len({p["item"] for p in plan})},
    }, ensure_ascii=False, indent=1, default=dict))


if __name__ == "__main__":
    main()
