"""공통 모호함 벤치마크 - 채점 신뢰도 확인

사람 판정과 자동 채점기 판정을 비교한다.

입력
  --judge   judge_pipeline.py 결과 (judgments_<채점기>.csv)
  --human   사람 판정 CSV 1개 이상. 파일 하나 = 판정자 한 명.
            make_human_sheet.py 시트를 채운 파일(jid, 판정)이면 --key results/human/human_key.csv 를 함께 준다.
            (model, pid, label) 열로 된 파일도 받는다.
  --plan    (선택) gold_sample_plan.csv. 있으면 표본 구분(split)별로도 보고한다.
출력 (--outdir)
  agreement.json      수치 요약
  disagreements.csv   채점기와 사람 정답이 다른 줄 (지시문 고칠 때 보는 파일)

지표
  사람끼리:     크리펜도르프 알파(명목) — CLAMBER 부록 D와 같은 지표, 기준 0.70
  채점기–사람:  7종/3종 일치율, 코헨 카파, 모호함 인지 여부(두 경우 다·되물음 vs 나머지) 카파 — 목표 0.80

사용 예
  python judge/validate_judge.py --human results/human/human_consensus.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import paths  # noqa: E402
import argparse
import collections
import csv
import json
from itertools import combinations
from pathlib import Path

AWARE = {"두 경우 다", "되물음"}


def read(path):
    with open(path, encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def cohen_kappa(a, b):
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = collections.Counter(a), collections.Counter(b)
    pe = sum(ca[k] * cb.get(k, 0) for k in ca) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def kripp_alpha_nominal(units):
    """units: 항목마다 판정자들의 라벨 리스트 (2개 이상인 항목만 사용)"""
    units = [u for u in units if len(u) >= 2]
    coinc = collections.Counter()
    for u in units:
        m = len(u)
        for i, j in ((i, j) for i in range(m) for j in range(m) if i != j):
            coinc[(u[i], u[j])] += 1 / (m - 1)
    n_c = collections.Counter()
    for (c, _), v in coinc.items():
        n_c[c] += v
    n = sum(n_c.values())
    if n <= 1:
        return None
    do = sum(v for (c, k), v in coinc.items() if c != k)
    de = sum(n_c[c] * n_c[k] for c in n_c for k in n_c if c != k) / (n - 1)
    return 1.0 if de == 0 else 1 - do / de


def summarize(pairs, cond_kind):
    """pairs: [(채점기 라벨, 사람 라벨)]"""
    if not pairs:
        return {}
    j, h = [p[0] for p in pairs], [p[1] for p in pairs]
    res = {"n": len(pairs), "일치율": round(sum(x == y for x, y in pairs) / len(pairs), 3),
           "카파": round(cohen_kappa(j, h), 3)}
    if cond_kind == "ambiguous":
        ja, ha = [x in AWARE for x in j], [x in AWARE for x in h]
        res["인지여부_일치율"] = round(sum(x == y for x, y in zip(ja, ha)) / len(ja), 3)
        res["인지여부_카파"] = round(cohen_kappa(ja, ha), 3)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default=str(paths.JUDGMENT_FILE))
    ap.add_argument("--human", required=True, nargs="+")
    ap.add_argument("--plan", default=str(paths.JUDGE_WORK / "gold_sample_plan.csv"))
    ap.add_argument("--key", help="make_human_sheet.py가 만든 human_key.csv (시트 형식으로 넣을 때)")
    ap.add_argument("--outdir", default=str(paths.HUMAN / "check"))
    a = ap.parse_args()

    judge = {(r["model"], int(r["pid"])): r for r in read(a.judge)}
    keymap = {r["jid"]: (r["model"], int(r["pid"])) for r in read(a.key)} if a.key else {}

    def load_human(path):
        """(model, pid, label) 형식 또는 make_human_sheet.py 시트(jid, 판정) 형식 모두 받음"""
        rows, out = read(path), {}
        for r in rows:
            if "jid" in r:
                if not keymap:
                    raise SystemExit("시트 형식(jid)을 읽으려면 --key results/human/human_key.csv 가 필요합니다.")
                k, lab = keymap[r["jid"]], (r.get("판정") or "").strip()
            else:
                k, lab = (r["model"], int(r["pid"])), (r.get("label") or "").strip()
            if lab:
                out[k] = lab
        return out

    humans = {Path(p).stem: load_human(p) for p in a.human}
    split = {}
    if a.plan:
        split = {(r["model"], int(r["pid"])): r["split"] for r in read(a.plan)}

    keys = sorted(set().union(*[set(h) for h in humans.values()]))
    report = {"판정자": list(humans), "사람_판정_건수": len(keys)}

    # 1) 사람끼리 일치도
    if len(humans) >= 2:
        units = [[h[k] for h in humans.values() if k in h] for k in keys]
        report["사람끼리_크리펜도르프_알파"] = round(kripp_alpha_nominal(units), 3)
        report["사람끼리_코헨_카파"] = {f"{x}-{y}": round(cohen_kappa(*zip(*[(humans[x][k], humans[y][k]) for k in keys
                                                                         if k in humans[x] and k in humans[y]])), 3)
                                  for x, y in combinations(humans, 2)}

    # 2) 정답 세트: 모든 판정자가 같은 라벨을 준 줄 (갈린 줄은 합의가 필요하므로 따로 뺌)
    gold, need_consensus = {}, []
    for k in keys:
        labs = [h[k] for h in humans.values() if k in h]
        if len(set(labs)) == 1:
            gold[k] = labs[0]
        else:
            need_consensus.append(k)
    report["정답세트_건수"] = len(gold)
    report["사람끼리_갈려_합의_필요"] = len(need_consensus)

    # 3) 채점기 vs 정답
    groups = collections.defaultdict(list)
    dis = []
    for k, g in gold.items():
        if k not in judge:
            continue
        jr = judge[k]
        kind = "ambiguous" if jr["cond"] == "ambiguous" else "clear"
        sp = split.get(k, "all")
        for key in [("전체", kind), (sp, kind), ("모델:" + k[0], kind)]:
            groups[key].append((jr["label"], g))
        if jr["label"] != g:
            dis.append({"model": k[0], "pid": k[1], "item": jr["item"], "lang": jr["lang"], "cond": jr["cond"],
                        "split": sp, "사람": g, "채점기": jr["label"], "채점기_이유": jr["reason"]})
    report["채점기_대_사람"] = {f"{g} · {kind}": summarize(p, kind) for (g, kind), p in sorted(groups.items())}

    # 혼동 행렬 (모호 질문)
    cm = collections.Counter((judge[k]["label"], g) for k, g in gold.items()
                             if k in judge and judge[k]["cond"] == "ambiguous")
    report["혼동행렬_모호(채점기→사람)"] = {f"{x} → {y}": v for (x, y), v in sorted(cm.items())}

    test_amb = report["채점기_대_사람"].get("test · ambiguous") or report["채점기_대_사람"].get("전체 · ambiguous", {})
    kap = test_amb.get("인지여부_카파")
    report["판정"] = ("채점기 사용 가능 (인지 여부 카파 ≥ 0.80)" if kap is not None and kap >= 0.8
                    else "지시문 수정 필요 (인지 여부 카파 < 0.80)" if kap is not None else "비교할 데이터 없음")

    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    (out / "agreement.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(out / "disagreements.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=["model", "pid", "item", "lang", "cond", "split", "사람", "채점기", "채점기_이유"])
        w.writeheader(); w.writerows(dis)
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
