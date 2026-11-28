"""모델 6개에 프롬프트 1,080개를 넣고 답을 받는다.

  8B급 공개 모델 4개 (GPU 필요, L4 이상)
    qwen    Qwen/Qwen3-8B
    llama   meta-llama/Llama-3.1-8B-Instruct   (Hugging Face 접근 승인 필요)
    kanana  kakaocorp/kanana-1.5-8b-instruct-2505
    exaone  LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct  (transformers==5.0.0 권장, 아래 보정 포함)
  API 모델 2개 (GPU 불필요)
    gpt     OpenAI gpt-6.2-sol                  (OPENAI_API_KEY)
    kexaone LG EXAONE API k-exaone_v2.5         (EXAONE_API_KEY, 하루 호출 한도 있음)

생성 설정 (실험에 쓴 그대로)
  공개 모델: greedy(do_sample=False), max_new_tokens=150, 배치 8, bfloat16, Qwen3는 생각 모드 끔
  GPT: 기본 설정 그대로 (모델이 temperature를 받지 않음)
  K-EXAONE: temperature=0, reasoning_effort=low(추론을 끌 수 없어 가장 약하게), max_tokens=4096

결과: results/replies/replies_<모델>.csv  (끊겨도 다시 실행하면 이어서 받음)

명령줄 사용
  python run/models.py qwen llama kanana     # GPU에서
  python run/models.py exaone                # transformers==5.0.0 환경에서
  python run/models.py gpt kexaone           # API
"""
import gc
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import paths  # noqa: E402
from common.keys import load_keys  # noqa: E402

HF_MODELS = {
    "qwen": "Qwen/Qwen3-8B",
    "llama": "meta-llama/Llama-3.1-8B-Instruct",
    "kanana": "kakaocorp/kanana-1.5-8b-instruct-2505",
    "exaone": "LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct",
}
API_MODELS = {
    "gpt": dict(base_url=None, model_id="gpt-6.2-sol", key="OPENAI_API_KEY", kwargs={}),
    "kexaone": dict(base_url="https://api.exaone.ai/v1", model_id="k-exaone_v2.5", key="EXAONE_API_KEY",
                    kwargs=dict(temperature=0, max_tokens=4096, extra_body={"reasoning_effort": "low"})),
}
MAX_NEW_TOKENS = 150
GEN_BATCH = 8
META_COLS = ["pid", "item", "type", "format", "lang", "order", "cond", "question", "expected"]


def load_prompts():
    P = [json.loads(l) for l in open(paths.PROMPTS, encoding="utf-8")]
    meta = pd.DataFrame([{k: p[k] for k in META_COLS} for p in P])
    return P, meta


def clean(text):
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()   # 생각 블록이 섞이면 제거


def out_path(key):
    return paths.REPLIES / f"replies_{key}.csv"


def save(key, meta, rows):
    df = meta.merge(pd.DataFrame(rows, columns=["pid", "reply"]), on="pid")
    df.insert(0, "model", key)
    df.to_csv(out_path(key), index=False, encoding="utf-8-sig")
    return df


# ───────────────────────── EXAONE 3.5 보정 ─────────────────────────
def patch_exaone():
    """EXAONE 3.5의 자체 코드(trust_remote_code)가 최신 transformers 5.x와 인자 이름이 달라 생기는 오류를 막는다.
    (input_embeds → inputs_embeds, 받지 않는 인자 빼기, 5.0.0에 없는 get_interface 붙이기)"""
    import functools
    import inspect
    import transformers.masking_utils as mu
    from transformers.modeling_utils import AttentionInterface

    def fix(f):
        if getattr(f, "_exaone_fix", False):
            return f
        ps = inspect.signature(f).parameters
        takes_any = any(v.kind == v.VAR_KEYWORD for v in ps.values())

        @functools.wraps(f)
        def g(*a, **k):
            if "input_embeds" in k and "input_embeds" not in ps and "inputs_embeds" in ps:
                k["inputs_embeds"] = k.pop("input_embeds")
            if not takes_any:
                k = {x: v for x, v in k.items() if x in ps}
            return f(*a, **k)
        g._exaone_fix = True
        return g

    for n in [n for n in dir(mu) if n.startswith("create_") and n.endswith("mask") and callable(getattr(mu, n))]:
        setattr(mu, n, fix(getattr(mu, n)))
        for mod in [m for k, m in list(sys.modules.items()) if "EXAONE" in k and m is not None]:
            if hasattr(mod, n):
                setattr(mod, n, getattr(mu, n))
    if not hasattr(AttentionInterface, "get_interface"):
        AttentionInterface.get_interface = lambda self, name, default: default if name in (None, "eager") else self[name]


# ───────────────────────── 공개 모델 (GPU) ─────────────────────────
def run_hf(key):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    P, meta = load_prompts()
    if out_path(key).exists() and len(pd.read_csv(out_path(key))) == len(P):
        print(f"{key}: 저장된 결과 사용 → {out_path(key)}")
        return pd.read_csv(out_path(key))
    assert torch.cuda.is_available(), "GPU 런타임이 아닙니다."
    name = HF_MODELS[key]
    remote = key == "exaone"
    if remote:
        patch_exaone()
    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=remote)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map="cuda",
                                                 trust_remote_code=remote).eval()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    texts = [tok.apply_chat_template(p["messages"], tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False)          # Qwen3용. 다른 모델은 무시
             for p in P]
    replies = []
    with torch.no_grad():
        for i in range(0, len(texts), GEN_BATCH):
            enc = tok(texts[i:i + GEN_BATCH], return_tensors="pt", padding=True,
                      add_special_tokens=False).to(model.device)
            out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                 temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
            replies += [clean(r) for r in tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]
            print(f"{key}: {min(i + GEN_BATCH, len(texts))}/{len(texts)}")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return save(key, meta, list(zip([p["pid"] for p in P], replies)))


# ───────────────────────── API 모델 ─────────────────────────
def run_api(key):
    from openai import APIError, OpenAI, RateLimitError

    cfg = API_MODELS[key]
    load_keys(required=[cfg["key"]])
    client = OpenAI(api_key=os.environ[cfg["key"]], base_url=cfg["base_url"])
    P, meta = load_prompts()
    rows = pd.read_csv(out_path(key))[["pid", "reply"]].values.tolist() if out_path(key).exists() else []
    done = {r[0] for r in rows}
    todo = sorted([p for p in P if p["pid"] not in done], key=lambda p: (p["cond"] != "ambiguous", p["pid"]))
    print(f"{key}: 받은 답 {len(done)}개 | 남은 몫 {len(todo)}개 (모호 질문 먼저)")
    try:
        for n, p in enumerate(todo, 1):
            r = client.chat.completions.create(model=cfg["model_id"], messages=p["messages"], **cfg["kwargs"])
            rows.append([p["pid"], clean(r.choices[0].message.content)])
            save(key, meta, rows)                          # 하나씩 저장해서 끊겨도 이어감
            if n % 20 == 0:
                print(f"{key}: {len(rows)}/{len(P)}")
    except (RateLimitError, APIError) as e:
        print("API 오류로 멈췄습니다. 한도 때문이면 나중에 다시 실행하면 이어서 받습니다.\n", e)
    df = save(key, meta, rows)
    print(f"{key}: {len(df)}/{len(P)} → {out_path(key)}")
    return df


def run(key):
    return run_hf(key) if key in HF_MODELS else run_api(key)


if __name__ == "__main__":
    keys = sys.argv[1:] or list(HF_MODELS) + list(API_MODELS)
    for k in keys:
        run(k)
