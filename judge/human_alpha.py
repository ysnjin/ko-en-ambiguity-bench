"""사람 판정자 A·B 사이의 일치도 (크리펜도르프 알파, 명목)

  처음 판정            : A·B가 각자 낸 판정 그대로
  확정 규칙 적용 뒤    : 불일치 31건을 합의할 때 확정한 규칙("두 대상의 상태를 모두 말하면 두 경우 다")으로
                         정리된 14건을 규칙대로 맞춘 뒤의 일치도
                         (규칙이 판정 전에 공유되지 않아 생긴 불일치를 뺀 값)

입력: results/human/human_A.csv, human_B.csv, consensus_31.csv
출력: results/human/agreement_human_alpha.json

사용: python judge/human_alpha.py
"""
import collections
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import paths  # noqa: E402


def read(p):
    with open(p, encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def alpha(a, b):
    """두 판정자, 빠진 값 없음, 명목 척도"""
    vals = a + b
    n = len(vals)
    cnt = collections.Counter(vals)
    d_o = sum(x != y for x, y in zip(a, b)) * 2 / n
    d_e = sum(cnt[i] * cnt[j] for i in cnt for j in cnt if i != j) / (n * (n - 1))
    return 1 - d_o / d_e


def main():
    A = {r["jid"]: r["판정"].strip() for r in read(paths.HUMAN / "human_A.csv")}
    B = {r["jid"]: r["판정"].strip() for r in read(paths.HUMAN / "human_B.csv")}
    C = read(paths.HUMAN / "consensus_31.csv")
    ruled = {r["jid"]: r["합의 판정"] for r in C if (r.get("새 규칙 적용") or "").strip()}
    jids = sorted(A)
    a0, b0 = [A[j] for j in jids], [B[j] for j in jids]
    a1 = [ruled.get(j, A[j]) for j in jids]
    b1 = [ruled.get(j, B[j]) for j in jids]
    out = {
        "n": len(jids),
        "불일치_건수_처음": sum(x != y for x, y in zip(a0, b0)),
        "알파_처음": round(alpha(a0, b0), 3),
        "확정_규칙으로_정리된_건수": len(ruled),
        "알파_확정_규칙_적용_뒤": round(alpha(a1, b1), 3),
    }
    (paths.HUMAN / "agreement_human_alpha.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
