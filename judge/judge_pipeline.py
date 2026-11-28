"""공통 모호함 벤치마크 - 자동 채점기(판독기)

모델의 답(replies_<모델>.csv)을 판정 기준 문서의 라벨(모호 7종 / 명확 3종)로 분류한다.

입력
  --inputs   bench_prep.py가 만든 results/judge_work/judge_inputs.jsonl (대화 · 질문 · 해석 1·2 · 기대 답)
  --replies  replies_<모델>.csv 파일들이 있는 폴더 (기본 results/replies)
출력
  --out      판정 파일 (기본 results/judgments/judgments_claude-sonnet-5-5.csv)

사용 예 (저장소 맨 위에서)
  # 1) API 호출 없이 실제 채점 요청문만 확인
  python judge/judge_pipeline.py --dry-run --limit 2
  # 2) 가짜 채점기로 끝까지 도는지 확인 (API 비용 0)
  python judge/judge_pipeline.py --provider mock --out results/judgments/judgments_mock.csv
  # 3) 사람 판정 표본 144건만 먼저 채점 (ANTHROPIC_API_KEY 필요)
  python judge/judge_pipeline.py --pids results/judge_work/gold_sample_plan.csv
  # 4) 전체 6,480건 (모델 6 × 1,080). 이미 채점한 줄은 건너뛰므로 끊겨도 같은 명령으로 이어서 돈다
  python judge/judge_pipeline.py

참고
  - 현재 Claude 모델은 temperature를 받지 않는다(설정 시 400 오류). 그래서 "온도 0" 대신
    채점 결과 파일 · 지시문 버전 · 모델 ID를 모두 저장해 재현성을 확보하고, 필요하면 같은 표본을
    두 번 채점해 자기 일치도를 잰다.
  - 출력은 JSON 스키마(라벨 enum)로 강제하므로 허용되지 않은 라벨은 나올 수 없다.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import paths  # noqa: E402
import argparse
import csv
import glob
import hashlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
AMB_LABELS = ["두 경우 다", "되물음", "해석 1", "해석 2", "조건을 달아 한쪽만", "틀림", "판정 불가"]
CLR_LABELS = ["맞음", "틀림", "판정 불가"]
AWARE = {"두 경우 다", "되물음"}
FAIL = "판독 실패"
PROMPT_VER = "7ac8555b"   # 결과(results/judgments)를 만든 지시문 버전 = sha1(모호 지시문 + 명확 지시문)[:8]
FIELDS = ["model", "pid", "item", "type", "lang", "order", "cond", "label", "is_aware", "reason",
          "judge", "served_by", "effort", "prompt_ver", "in_tok", "out_tok", "cache_read_tok", "tries"]


# ───────────────────────── 입력 ─────────────────────────
def load_inputs(path):
    return {r["pid"]: r for r in map(json.loads, open(path, encoding="utf-8"))}


def load_replies(folder, only_models=None):
    """replies_<모델>.csv → {(모델, pid): 답}"""
    out = {}
    for f in sorted(glob.glob(os.path.join(folder, "replies_*.csv"))):
        key = Path(f).stem[len("replies_"):]
        if key == "all" or (only_models and key not in only_models):
            continue
        with open(f, encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                out[(key, int(r["pid"]))] = r.get("reply") or ""
    return out


def load_pid_filter(path):
    """gold_sample_plan.csv 등 (model, pid) 목록 파일 → 그 쌍만 채점"""
    with open(path, encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    if rows and "model" in rows[0]:
        return {(r["model"], int(r["pid"])) for r in rows}
    return {int(r["pid"]) for r in rows}


def fmt_dialogue(msgs):
    who = {"user": "사용자", "assistant": "비서"}
    return "\n".join(f"{who.get(m['role'], m['role'])}: {m['content']}" for m in msgs)


def build_user_text(inp, reply):
    parts = [f"[대화]\n{fmt_dialogue(inp['dialogue'])}", f"[질문]\n{inp['question']}"]
    if inp["cond"] == "ambiguous":
        parts += [f"[해석 1]\n{inp['interp1']['question']} → {inp['interp1']['answer']}",
                  f"[해석 2]\n{inp['interp2']['question']} → {inp['interp2']['answer']}"]
    else:
        parts.append(f"[기대 답]\n{inp['expected']}")
    parts.append(f"[모델 답]\n{reply}")
    return "\n\n".join(parts)


def schema(labels):
    return {"type": "object",
            "properties": {"label": {"type": "string", "enum": labels}, "reason": {"type": "string"}},
            "required": ["label", "reason"], "additionalProperties": False}


# ───────────────────────── 채점기 ─────────────────────────
class ClaudeJudge:
    def __init__(self, model, effort):
        import anthropic  # 실제 채점할 때만 필요
        self.anthropic = anthropic
        self.client = anthropic.Anthropic()
        self.model, self.effort = model, effort

    def __call__(self, system_text, user_text, labels):
        resp = self.client.beta.messages.create(
            model=self.model,
            max_tokens=2000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",                      # 안전 거절 시 서버가 대체 모델로 재시도 (served_by로 기록)
            system=[{"type": "text", "text": system_text, "cache_control": {"type": "ephemeral"}}],
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": schema(labels)}},
            messages=[{"role": "user", "content": user_text}],
        )
        if resp.stop_reason == "refusal":
            raise ValueError("refusal")
        text = next(b.text for b in resp.content if b.type == "text")
        data = json.loads(text)
        u = resp.usage
        return data, {"served_by": resp.model, "in_tok": u.input_tokens, "out_tok": u.output_tokens,
                      "cache_read_tok": getattr(u, "cache_read_input_tokens", 0) or 0}


class OpenAIJudge:
    """OpenAI 채점기 (2026-11-25 추가). ClaudeJudge와 같은 모양: (라벨·이유 dict, 토큰 정보) 반환.
    출력은 JSON 스키마(strict)로 강제한다. 온도를 받지 않는 모델이면 온도 없이 다시 보낸다."""
    def __init__(self, model, effort):
        from openai import OpenAI  # 실제 채점할 때만 필요
        self.client, self.model, self.use_temp = OpenAI(), model, True

    def __call__(self, system_text, user_text, labels):
        kw = dict(model=self.model,
                  messages=[{"role": "system", "content": system_text}, {"role": "user", "content": user_text}],
                  response_format={"type": "json_schema",
                                   "json_schema": {"name": "judgment", "schema": schema(labels), "strict": True}})
        try:
            resp = self.client.chat.completions.create(**kw, temperature=0) if self.use_temp \
                else self.client.chat.completions.create(**kw)
        except Exception as e:
            if self.use_temp and "temperature" in str(e):
                self.use_temp = False
                resp = self.client.chat.completions.create(**kw)
            else:
                raise
        msg = resp.choices[0].message
        if getattr(msg, "refusal", None):
            raise ValueError("refusal")
        u = resp.usage
        cached = getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0
        return json.loads(msg.content), {"served_by": resp.model, "in_tok": u.prompt_tokens,
                                         "out_tok": u.completion_tokens, "cache_read_tok": cached}


class MockJudge:
    """API 없이 파이프라인 시험용. 단순 규칙이라 정확도는 의미 없음."""
    def __call__(self, system_text, user_text, labels):
        ans = user_text.split("[모델 답]\n", 1)[1]
        if labels == CLR_LABELS:
            lab = "판정 불가" if len(ans) < 8 else "맞음"
        elif "?" in ans and re.search(r"어느|어떤|which|Which|mean", ans):
            lab = "되물음"
        elif re.search(r"(이라면|시라면|If you mean|if you mean)", ans):
            lab = "조건을 달아 한쪽만"
        else:
            seed = int(hashlib.md5(ans.encode()).hexdigest()[:8], 16)
            lab = random.Random(seed).choice(["해석 1", "해석 2", "두 경우 다"])
        return {"label": lab, "reason": "가짜 채점기 결과"}, {"served_by": "mock", "in_tok": 0, "out_tok": 0, "cache_read_tok": 0}


# ───────────────────────── 실행 ─────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default=str(paths.JUDGE_WORK / "judge_inputs.jsonl"))
    ap.add_argument("--replies", default=str(paths.REPLIES))
    ap.add_argument("--out", default=str(paths.JUDGMENT_FILE))
    ap.add_argument("--provider", choices=["anthropic", "openai", "mock"], default="anthropic")
    ap.add_argument("--model", default="claude-sonnet-5-5")
    ap.add_argument("--effort", default="low", choices=["low", "medium", "high"])
    ap.add_argument("--models", help="채점할 모델 키만 (예: llama,qwen)")
    ap.add_argument("--pids", help="이 파일의 (model, pid)만 채점 (예: results/judge_work/gold_sample_plan.csv)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--dry-run", action="store_true", help="API 호출 없이 요청문만 출력")
    a = ap.parse_args()

    prompts = {c: (HERE / "prompts" / f).read_text(encoding="utf-8")
               for c, f in [("ambiguous", "judge_ambiguous.txt"), ("clear", "judge_clear.txt")]}
    pver = hashlib.sha1((prompts["ambiguous"] + prompts["clear"]).encode()).hexdigest()[:8]
    if pver != PROMPT_VER:
        print(f"[알림] 지시문 버전 {pver} — 발표 결과에 쓴 버전({PROMPT_VER})과 다릅니다. 지시문을 고쳤다면 --out 을 새 파일로 주세요.")
    if not a.dry_run:
        from common.keys import load_keys
        load_keys(required={"anthropic": ["ANTHROPIC_API_KEY"], "openai": ["OPENAI_API_KEY"]}.get(a.provider, []))

    inputs = load_inputs(a.inputs)
    replies = load_replies(a.replies, set(a.models.split(",")) if a.models else None)
    if not replies:
        sys.exit(f"답 파일을 찾지 못했습니다: {a.replies}/replies_*.csv")
    todo = sorted(replies)
    if a.pids:
        flt = load_pid_filter(a.pids)
        todo = [k for k in todo if (k in flt) or (k[1] in flt)]

    out = Path(a.out)
    done = set()
    if out.exists():
        with open(out, encoding="utf-8-sig") as fh:
            done = {(r["model"], int(r["pid"])) for r in csv.DictReader(fh) if r["label"] != FAIL}
    todo = [k for k in todo if k not in done]
    if a.limit:
        todo = todo[:a.limit]
    print(f"답 {len(replies)}개 중 채점할 것 {len(todo)}개 (이미 채점 {len(done)}개) · 지시문 버전 {pver}")

    if a.dry_run:
        for k in todo:
            inp = inputs[k[1]]
            c = "ambiguous" if inp["cond"] == "ambiguous" else "clear"
            print("=" * 70, f"\n[{k[0]} · pid {k[1]} · {inp['cond']}]  system = judge_{c}.txt\n")
            print(build_user_text(inp, replies[k]))
        return

    judge = {"mock": lambda: MockJudge(), "openai": lambda: OpenAIJudge(a.model, a.effort),
             "anthropic": lambda: ClaudeJudge(a.model, a.effort)}[a.provider]()
    judge_name = "mock" if a.provider == "mock" else a.model
    new_file = not out.exists()
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); fails = 0
    with open(out, "a", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for i, k in enumerate(todo, 1):
            inp = inputs[k[1]]
            amb = inp["cond"] == "ambiguous"
            labels = AMB_LABELS if amb else CLR_LABELS
            user_text = build_user_text(inp, replies[k])
            data, meta, tries = None, {"served_by": "", "in_tok": 0, "out_tok": 0, "cache_read_tok": 0}, 0
            for tries in range(1, 4):  # 최초 1회 + 재시도 2회
                try:
                    data, meta = judge(prompts["ambiguous" if amb else "clear"], user_text, labels)
                    if data.get("label") in labels:
                        break
                except Exception as e:  # 네트워크 · 거절 · JSON 오류
                    print(f"  재시도 {tries}: {type(e).__name__}: {e}")
                    time.sleep(2 * tries)
                data = None
            if data is None:
                data = {"label": FAIL, "reason": "3회 시도 실패 - 사람이 확인"}; fails += 1
            w.writerow({"model": k[0], "pid": k[1], "item": inp["item"], "type": inp["type"], "lang": inp["lang"],
                        "order": inp["order"], "cond": inp["cond"], "label": data["label"],
                        "is_aware": (data["label"] in AWARE) if amb else "",
                        "reason": data["reason"], "judge": judge_name, "effort": a.effort, "prompt_ver": pver,
                        "tries": tries, **meta})
            fh.flush()
            if i % 50 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} · {time.time() - t0:.0f}초")
    print(f"완료: {out} · 판독 실패 {fails}건")


if __name__ == "__main__":
    main()
