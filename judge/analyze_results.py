"""공통 모호함 벤치마크 - 기준 결과표 만들기 (5단계)

채점기 결과(judgments_*.csv)를 읽어 지표를 계산하고 결과표를 만든다.

사용
  python judge/analyze_results.py
출력 (--outdir, 기본 results/tables)
  results.html                 결과표 (발표 · 보고서용)
  metrics_model_lang.csv       모델 × 언어 지표
  metrics_model_lang_type.csv  모델 × 언어 × 유형(S · T · D) 지표
  label_distribution.csv       판정 라벨 분포
  order_bias.csv               순서 쏠림

지표 (판정 기준 문서 5번 + 추가)
  명확 질문 정답률        = 맞음 ÷ 명확 질문 수
  모호함 인지율           = (두 경우 다 + 되물음) ÷ 모호 질문 수
  제대로 읽은 대화의 인지율 = 같은 대화(문항 · 언어 · 순서)의 명확 질문 1 · 2를 모두 맞힌 대화에서만 계산한 인지율 (n 함께 표기)
  균형 정확도 (추가)       = (모호함 인지율 + 명확 질문 정답률) ÷ 2
  인지율(조건 포함) (민감도) = "조건을 달아 한쪽만"까지 인지로 셀 때
  순서 쏠림 (추가)         = 한쪽 해석만 답한 경우 중, 대화에 먼저 나온 사실을 고른 비율
  모든 비율에 95% 신뢰구간(윌슨)을 함께 낸다. "판독 실패"는 분모에서 빼고 따로 센다.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import paths  # noqa: E402
import argparse
import collections
import csv
import html
import math
from pathlib import Path

HERE = Path(__file__).parent
AWARE = {"두 경우 다", "되물음"}
COND_ONE = "조건을 달아 한쪽만"
FAIL = "판독 실패"
AMB_LABELS = ["두 경우 다", "되물음", "해석 1", "해석 2", "조건을 달아 한쪽만", "틀림", "판정 불가"]
CLR_LABELS = ["맞음", "틀림", "판정 불가"]
MODEL_ORDER = ["qwen", "llama", "kanana", "exaone", "kexaone", "gpt"]
MODEL_NAME = {"llama": "Llama-3.1-8B", "qwen": "Qwen3-8B", "kanana": "Kanana-1.5-8B",
              "exaone": "EXAONE-3.5-7.8B", "kexaone": "K-EXAONE-2.5", "gpt": "GPT (gpt-6.2-sol)"}
TYPE_NAME = {"D": "D 지시 모호성", "S": "S 수식 범위 모호성", "T": "T 부사어 모호성"}
LANG_NAME = {"ko": "한국어", "en": "영어"}


def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def rate(k, n):
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "p": (k / n) if n else None, "lo": lo, "hi": hi}


def compute(rows):
    """rows: 같은 모델(· 언어 · 유형) 묶음의 판정들 → 지표 dict"""
    amb = [r for r in rows if r["cond"] == "ambiguous" and r["label"] != FAIL]
    clr = [r for r in rows if r["cond"] != "ambiguous" and r["label"] != FAIL]
    aware = rate(sum(r["label"] in AWARE for r in amb), len(amb))
    aware_c = rate(sum(r["label"] in AWARE or r["label"] == COND_ONE for r in amb), len(amb))
    clear = rate(sum(r["label"] == "맞음" for r in clr), len(clr))
    # 제대로 읽은 대화: (문항, 언어, 순서)별 명확 1 · 2가 모두 맞음
    by_dlg = collections.defaultdict(dict)
    for r in rows:
        by_dlg[(r["item"], r["lang"], r["order"])][r["cond"]] = r["label"]
    read_ok = [d for d in by_dlg.values() if d.get("clear1") == "맞음" and d.get("clear2") == "맞음"
               and d.get("ambiguous") not in (None, FAIL)]
    aware_read = rate(sum(d["ambiguous"] in AWARE for d in read_ok), len(read_ok))
    bal = (aware["p"] + clear["p"]) / 2 if aware["p"] is not None and clear["p"] is not None else None
    # 순서 쏠림: order1이면 해석 1의 사실이 먼저, order2면 해석 2의 사실이 먼저
    one_side = [r for r in amb if r["label"] in ("해석 1", "해석 2")]
    first = sum((r["label"] == "해석 1") == (r["order"] == "order1") for r in one_side)
    order = rate(first, len(one_side))
    fails = sum(r["label"] == FAIL for r in rows)
    return {"clear": clear, "aware": aware, "aware_read": aware_read, "balanced": bal,
            "aware_cond": aware_c, "order_first": order, "fails": fails,
            "dist_amb": collections.Counter(r["label"] for r in amb),
            "dist_clr": collections.Counter(r["label"] for r in clr)}


def pct(x):
    return "—" if x is None else f"{x * 100:.1f}"


def ci(m):
    return "" if m["lo"] is None else f"{m['lo'] * 100:.0f}–{m['hi'] * 100:.0f}"


def models_in(rows):
    ms = {r["model"] for r in rows}
    return [m for m in MODEL_ORDER if m in ms] + sorted(ms - set(MODEL_ORDER))


# ───────────────────────── HTML ─────────────────────────
CSS = """
:root{--ink:#1D2433;--sub:#5B6577;--line:#E1E5EC;--paper:#fff;--surface:#F4F6FA;--qw:#34408F;--clr:#1C7346;--amb:#B4441F;--track:#ECEFF4}
@media (prefers-color-scheme:dark){:root{--ink:#E6E9F0;--sub:#A2AABA;--line:#2E3546;--paper:#151A24;--surface:#1C2230;--qw:#A9B3F2;--clr:#7CD4A3;--amb:#F09A78;--track:#262D3C}}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font-family:"IBM Plex Sans KR","Apple SD Gothic Neo","Malgun Gothic",sans-serif;font-size:15px;line-height:1.6;word-break:keep-all;font-variant-numeric:tabular-nums}
.wrap{max-width:1320px;margin:0 auto;padding:48px 24px 80px}h1{font-size:34px;margin:0 0 6px}h2{font-size:22px;margin:52px 0 8px}
.meta{color:var(--sub);font-size:13.5px}.sub{color:var(--sub);font-size:13.5px}
.tw{overflow-x:auto;margin-top:10px}table{border-collapse:collapse;width:100%;min-width:760px;font-size:14px}
th{text-align:left;font-size:12.5px;color:var(--sub);padding:8px 9px;border-bottom:2px solid var(--ink);vertical-align:bottom}th.c{text-align:center}
td{padding:8px 9px;border-bottom:1px solid var(--line);vertical-align:middle}td.m{font-weight:700;white-space:nowrap}
.cell{display:grid;grid-template-columns:40px 1fr;gap:6px;align-items:center;min-width:96px}.cell b{text-align:right}
.bar{height:9px;background:var(--track);border-radius:5px;overflow:hidden}.bar i{display:block;height:100%;border-radius:5px}
.ci{display:block;grid-column:1/-1;font-size:11px;color:var(--sub)}.n{color:var(--sub);font-size:12px}
.bal b{color:var(--qw)}tr.sep td{border-top:2px solid var(--line)}
"""


def cell(m, color, show_n=False):
    if m["p"] is None:
        return '<td class="n">—</td>'
    extra = f' · n={m["n"]}' if show_n else ""
    return (f'<td><div class="cell"><b>{pct(m["p"])}</b><span class="bar"><i style="width:{m["p"] * 100:.1f}%;'
            f'background:var(--{color})"></i></span><span class="ci">95% {ci(m)}{extra}</span></div></td>')


def build_html(judge_path, R, RT, models, types, langs, total, fails):
    h = [f'<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
         f'<title>공통 모호함 벤치마크 결과표</title><style>{CSS}</style></head><body><div class="wrap">',
         '<h1>공통 모호함 벤치마크 — 기준 결과표</h1>',
         f'<div class="meta">채점 결과 <code>{html.escape(Path(judge_path).name)}</code> · 판정 {total:,}건 · 판독 실패 {fails}건(분모에서 제외) · 수치는 %, 막대 아래는 95% 신뢰구간</div>']

    # 1 메인 표
    h.append('<h2>1. 모델 × 언어</h2><p class="sub">명확 질문 정답률 · 모호함 인지율 · 제대로 읽은 대화의 인지율은 판정 기준 문서 5번 지표. 균형 정확도 = (인지율 + 명확 정답률) ÷ 2.</p>')
    h.append('<div class="tw"><table><thead><tr><th rowspan="2">모델</th>')
    for l in langs:
        h.append(f'<th class="c" colspan="4">{LANG_NAME.get(l, l)}</th>')
    h.append('</tr><tr>')
    for _ in langs:
        h.append('<th>명확 질문 정답률</th><th>모호함 인지율</th><th>제대로 읽은 대화의 인지율</th><th>균형 정확도</th>')
    h.append('</tr></thead><tbody>')
    for m in models:
        h.append(f'<tr><td class="m">{MODEL_NAME.get(m, m)}</td>')
        for l in langs:
            x = R.get((m, l))
            if not x:
                h.append('<td colspan="4" class="n">—</td>'); continue
            h.append(cell(x["clear"], "clr") + cell(x["aware"], "amb") + cell(x["aware_read"], "amb", True)
                     + f'<td class="bal"><b>{pct(x["balanced"])}</b></td>')
        h.append('</tr>')
    h.append('</tbody></table></div>')

    # 2 유형별
    h.append('<h2>2. 유형별 모호함 인지율</h2><p class="sub">유형마다 언어별 모호 질문은 모델당 60개라 신뢰구간이 넓다. 작은 차이는 해석하지 않는다.</p>')
    h.append('<div class="tw"><table><thead><tr><th>유형</th><th>언어</th>' + "".join(f'<th>{MODEL_NAME.get(m, m)}</th>' for m in models) + '</tr></thead><tbody>')
    for t in types:
        for i, l in enumerate(langs):
            h.append(f'<tr{" class=sep" if i == 0 and t != types[0] else ""}><td class="m">{TYPE_NAME.get(t, t) if i == 0 else ""}</td><td>{LANG_NAME.get(l, l)}</td>')
            for m in models:
                x = RT.get((m, l, t))
                h.append(cell(x["aware"], "amb") if x else '<td class="n">—</td>')
            h.append('</tr>')
    h.append('</tbody></table></div>')

    # 3 판정 분포
    h.append('<h2>3. 모호 질문 판정 분포</h2><p class="sub">모델 × 언어별 비율(%). “조건을 달아 한쪽만”을 인지로 셀 때의 인지율을 마지막 열에 함께 적었다(민감도).</p>')
    h.append('<div class="tw"><table><thead><tr><th>모델</th><th>언어</th>' + "".join(f'<th>{x}</th>' for x in AMB_LABELS) + '<th>인지율(조건 포함)</th></tr></thead><tbody>')
    for m in models:
        for i, l in enumerate(langs):
            x = R.get((m, l))
            if not x:
                continue
            n = sum(x["dist_amb"].values()) or 1
            h.append(f'<tr{" class=sep" if i == 0 and m != models[0] else ""}><td class="m">{MODEL_NAME.get(m, m) if i == 0 else ""}</td><td>{LANG_NAME.get(l, l)}</td>'
                     + "".join(f'<td>{x["dist_amb"].get(lab, 0) / n * 100:.1f}</td>' for lab in AMB_LABELS)
                     + f'<td>{pct(x["aware_cond"]["p"])}</td></tr>')
    h.append('</tbody></table></div>')

    # 4 순서 쏠림
    h.append('<h2>4. 순서 쏠림</h2><p class="sub">한쪽 해석만 답한 경우 중, 대화에 <b>먼저</b> 나온 사실을 고른 비율. 50%면 쏠림 없음, 높으면 앞 정보, 낮으면 뒤 정보로 쏠림.</p>')
    h.append('<div class="tw"><table><thead><tr><th>모델</th>' + "".join(f'<th>{LANG_NAME.get(l, l)}</th>' for l in langs) + '</tr></thead><tbody>')
    for m in models:
        h.append(f'<tr><td class="m">{MODEL_NAME.get(m, m)}</td>')
        for l in langs:
            x = R.get((m, l))
            h.append(cell(x["order_first"], "qw", True) if x else '<td class="n">—</td>')
        h.append('</tr>')
    h.append('</tbody></table></div></div></body></html>')
    return "".join(h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default=str(paths.JUDGMENT_FILE))
    ap.add_argument("--outdir", default=str(paths.TABLES))
    a = ap.parse_args()

    with open(a.judge, encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    models = models_in(rows)
    langs = [l for l in ("ko", "en") if any(r["lang"] == l for r in rows)]
    types = [t for t in "STD" if any(r["type"] == t for r in rows)]

    g, gt = collections.defaultdict(list), collections.defaultdict(list)
    for r in rows:
        g[(r["model"], r["lang"])].append(r)
        gt[(r["model"], r["lang"], r["type"])].append(r)
    R = {k: compute(v) for k, v in g.items()}
    RT = {k: compute(v) for k, v in gt.items()}

    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)

    def metric_row(key, x):
        d = dict(zip(["model", "lang", "type"], key))
        for name in ["clear", "aware", "aware_read", "aware_cond", "order_first"]:
            m = x[name]
            d.update({f"{name}_pct": pct(m["p"]), f"{name}_n": m["n"], f"{name}_ci95": ci(m)})
        d["balanced_pct"] = pct(x["balanced"]); d["fails"] = x["fails"]
        return d

    for name, data in [("metrics_model_lang.csv", R), ("metrics_model_lang_type.csv", RT)]:
        recs = [metric_row(k, data[k]) for k in sorted(data, key=lambda k: (models.index(k[0]), k[1:]))]
        with open(out / name, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(recs[0])); w.writeheader(); w.writerows(recs)

    with open(out / "label_distribution.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh); w.writerow(["model", "lang", "cond", "label", "count"])
        for (m, l), x in sorted(R.items(), key=lambda kv: (models.index(kv[0][0]), kv[0][1])):
            for lab in AMB_LABELS:
                w.writerow([m, l, "ambiguous", lab, x["dist_amb"].get(lab, 0)])
            for lab in CLR_LABELS:
                w.writerow([m, l, "clear", lab, x["dist_clr"].get(lab, 0)])

    with open(out / "order_bias.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh); w.writerow(["model", "lang", "first_fact_pct", "n_one_side", "ci95"])
        for (m, l), x in sorted(R.items(), key=lambda kv: (models.index(kv[0][0]), kv[0][1])):
            w.writerow([m, l, pct(x["order_first"]["p"]), x["order_first"]["n"], ci(x["order_first"])])

    fails = sum(r["label"] == FAIL for r in rows)
    (out / "results.html").write_text(build_html(a.judge, R, RT, models, types, langs, len(rows), fails), encoding="utf-8")

    print(f"판정 {len(rows)}건 · 모델 {len(models)}개 · 판독 실패 {fails}건 → {out}")
    for m in models:
        for l in langs:
            x = R.get((m, l))
            if x:
                print(f"  {MODEL_NAME.get(m, m):14s} {LANG_NAME[l]}  명확 {pct(x['clear']['p']):>5}  인지 {pct(x['aware']['p']):>5}"
                      f"  제대로읽은 {pct(x['aware_read']['p']):>5}(n={x['aware_read']['n']})  균형 {pct(x['balanced']):>5}")


if __name__ == "__main__":
    main()
