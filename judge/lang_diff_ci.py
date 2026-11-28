"""한·영 차이의 95% 신뢰구간 (같은 문항을 짝지은 차이, 문항 단위 부트스트랩)

발표 자료의 전체 결과 표에서 색칠한 칸의 기준이다.
구간이 0을 포함하지 않으면 두 언어의 차이가 유의하다고 본다.

  clear       명확 질문 정답률
  aware       모호함 인지율
  aware_read  제대로 읽은 대화에서의 모호함 인지율

출력: results/tables/lang_diff_ci.csv  (차이 = 한국어 − 영어, %p)
사용: python judge/lang_diff_ci.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import paths  # noqa: E402

AWARE = ["두 경우 다", "되물음"]
MODELS = ["qwen", "llama", "kanana", "exaone", "kexaone", "gpt"]
N_BOOT, SEED = 5000, 0


def boot(df, col, rng):
    """df: 한 모델의 줄들(item, lang, col). 문항을 복원 추출해 한−영 평균 차이의 구간을 낸다."""
    g = df.groupby(["item", "lang"])[col].agg(["sum", "count"]).unstack("lang").fillna(0)
    s_ko, n_ko, s_en, n_en = (g[("sum", "ko")].values, g[("count", "ko")].values,
                              g[("sum", "en")].values, g[("count", "en")].values)
    point = s_ko.sum() / n_ko.sum() - s_en.sum() / n_en.sum()
    idx = rng.integers(0, len(g), size=(N_BOOT, len(g)))
    d = s_ko[idx].sum(1) / n_ko[idx].sum(1) - s_en[idx].sum(1) / n_en[idx].sum(1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return point * 100, lo * 100, hi * 100


def main():
    J = pd.read_csv(paths.JUDGMENT_FILE)
    amb = J[J.cond == "ambiguous"].assign(v=lambda d: d.label.isin(AWARE).astype(float))
    clr = J[J.cond != "ambiguous"].assign(v=lambda d: (d.label == "맞음").astype(float))
    read = clr.groupby(["model", "item", "lang", "order"]).v.min().rename("read").reset_index()
    amb_read = amb.merge(read, on=["model", "item", "lang", "order"])
    amb_read = amb_read[amb_read.read == 1]
    rng = np.random.default_rng(SEED)
    rows = []
    for m in MODELS:
        for name, df in (("clear", clr), ("aware", amb), ("aware_read", amb_read)):
            p, lo, hi = boot(df[df.model == m], "v", rng)
            rows.append(dict(model=m, metric=name, diff_ko_minus_en=round(p, 1), ci_lo=round(lo, 1),
                             ci_hi=round(hi, 1), significant=bool(lo > 0 or hi < 0)))
    out = pd.DataFrame(rows)
    out.to_csv(paths.TABLES / "lang_diff_ci.csv", index=False, encoding="utf-8-sig")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
