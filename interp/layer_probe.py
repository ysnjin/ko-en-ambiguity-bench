"""[부록 · 예비] 층별 분석: 속으로 저울질한 것과 실제로 말한 것의 차이, 그리고 한·영 차이

질문
  모델이 모호함을 놓칠 때, 속(중간층)에서도 한쪽만 본 걸까, 두 답을 저울질하다가 마지막에 한쪽으로 단정한 걸까?
  그리고 그 차이가 한국어와 영어에서 다를까?

착안
  모든 질문이 예/아니요 질문이고, 답은 대부분 Yes/No/네/아니요로 시작한다.
  모호 질문은 해석 1이면 "네", 해석 2면 "아니요"가 맞다. 그래서 답이 시작되는 자리에서
  층마다 "예 쪽 확률"과 "아니요 쪽 확률"을 읽으면(로짓 렌즈), 모델이 속에서 두 답을 같이 보고 있었는지 알 수 있다.
  분류기를 학습시키지 않으므로, 질문 글자 같은 겉모양 단서를 학습할 위험이 없다.

하는 일
  extract  모델에 프롬프트 1,080개를 넣고(생성 없이 순전파 1번), 답이 시작되는 위치에서
           - 층별 내부 표현 (행동 탐침용)
           - 층별 로짓 렌즈: 예/아니요 토큰 확률 (영어 토큰 · 한국어 토큰 따로), 한글 · 라틴 토큰 전체 확률
           을 저장한다.
  analyze  GPU 없이 아래를 계산한다.
    L1. 결정 언어      한국어 질문에서 예/아니요 확률이 중간층에서는 영어 토큰(Yes/No)에, 마지막에는 한국어 토큰(네/아니요)에
                       실리는가. 속으로 쓰는 언어를 '답을 정하는 토큰'에서 직접 본다.
    L2. 저울질 곡선    층별 예/아니요 균형(0 = 한쪽 확신, 1 = 반반). 모호 질문 vs 명확 질문, 한 vs 영
    C.  속 vs 답       모델별 층 범위(MAIN_WINDOW)에서 모호 질문을 "저울질했나"로 나누고 실제 답과 비교한다.
                       한−영 차이에 문항 단위 부트스트랩 95% 신뢰구간을 붙인다.
    S.  민감도 표      층 범위(SENS_WINDOWS) × 기준(0.3 · 0.5 · 0.7)마다 모호 − 명확 저울질 차이와 95% 구간.
                       층 범위는 결과를 본 뒤 정했으므로, 부록에는 숫자 하나가 아니라 이 표 전체를 보인다.
    R.  저울질 비율    모호 질문 · 명확 질문의 저울질 비율, 모호 질문 중 알아챈 답 vs 놓친 답의 저울질 비율
    B.  행동 탐침      모호 질문만으로, 층별 표현을 보고 "실제 답에서 모호함을 알아챘나"를 맞히는 분류기
                       (알아챈 사례가 적어 예비 결과. 문항 단위 교차검증. 비교 기준 세 가지:
                        순열 검정 = 우연 수준, 프롬프트 글자만 쓴 분류기 = 겉모양 수준,
                        같은 구조의 무작위 가중치 모델 = 구조 · 토큰 · 길이 수준. 셋 다 넘어야 '학습으로 생긴 신호'다.
                        시험해 보니 무작위 가중치 모델도 AUC 0.75가 나왔다 → 이 대조군이 꼭 필요하다)

한계 (해석할 때)
  - 로짓 렌즈는 앞쪽 층에서 잘 안 맞는다(확률이 거의 0). 예/아니요 확률 합이 작은 층의 균형 값은 흔들린다 → 합도 같이 저장한다.
  - 답이 Yes/No로 시작하지 않는 경우(되묻는 답 등)도 있다. 그 경우에도 '첫 토큰 자리의 예/아니요 저울질'만 본다.
  - 예/아니요 토큰 묶음에 따라 값이 바뀐다. 처음에는 공백 없는 "아니요"의 첫 토큰 "아"가 빠져 있었고,
    넣고 나서 한국어 토큰으로 바뀐 뒤 층(Llama 29층~, Kanana 27층~)의 값이 크게 달라졌다. 지금은 넣은 상태가 기본이다.
  - 층 범위와 기준은 결과를 본 뒤 정했다 → 민감도 표(S)를 같이 보인다.
  - 모두 상관이다. "이 층의 신호 때문에 답이 달라진다"는 인과는 말할 수 없다.

사용 (저장소 맨 위 폴더에서)
  python interp/layer_probe.py extract llama kanana     # GPU (L4 이상). Llama는 HF 접근 승인 + HF_TOKEN 필요
  python interp/layer_probe.py extract llama kanana --random   # 대조군: 같은 구조, 무작위 가중치 (가중치 내려받기 없음)
  python interp/layer_probe.py analyze llama kanana     # CPU로도 됨 (행동 탐침 순열 검정 때문에 모델당 약 45분)
  python interp/layer_probe.py analyze llama kanana --no-probe   # 행동 탐침은 저장된 결과를 다시 씀 (몇 분)
결과: results/interp/  (층별 표현은 results/interp/cache/ 에 저장, git에 올리지 않음)
"""
import json
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import paths  # noqa: E402

HF_MODELS = {
    "llama": "meta-llama/Llama-3.1-8B-Instruct",
    "kanana": "kakaocorp/kanana-1.5-8b-instruct-2505",
    "qwen": "Qwen/Qwen3-8B",
}
OUT = paths.RESULTS / "interp"
CACHE = OUT / "cache"
AWARE = {"두 경우 다", "되물음"}
FAIL = "판정 불가"
SEED = 0
# 답 첫 단어 묶음. 각 단어의 첫 토큰(앞 공백 있음/없음, 대소문자)을 쓰고, 묶음마다 확률을 따로 저장한다.
# - "아직"은 "아직 안 했어요"(= 아니요)로 답을 시작하는 경우가 많아 아니요 쪽에 넣는다.
# - "아": Llama 3 · Kanana 토크나이저는 공백 없는 "아니요" · "아뇨" · "아직"을 "아" + 나머지로 쪼갠다.
#   답은 보통 공백 없이 시작하므로 이 "아"를 빼면 한국어 아니요 확률이 크게 빠진다
#   (마지막 층 한국어 질문의 예+아니요 확률 합: Llama 0.34 → 0.81, Kanana 0.43 → 0.68).
#   "아침", "아 맞다"에도 쓰이지만 실제 답 첫머리에서는 대부분 아니요 쪽이라 넣는다(따로 저장해 빼고도 계산 가능).
WORDS = {"yes_en": ["Yes", "yes", "YES"], "no_en": ["No", "no", "NO"],
         "yes_ko": ["네", "예"], "no_ko": ["아니요", "아니", "아뇨"],
         "ajik_ko": ["아직"], "a_ko": ["아"]}
YES_GROUPS = ["yes_en", "yes_ko"]
NO_GROUPS = ["no_en", "no_ko", "ajik_ko", "a_ko"]
KO_GROUPS = ["yes_ko", "no_ko", "ajik_ko", "a_ko"]
# 분석 층 범위. 결과를 본 뒤 정한 범위라는 점을 부록에 밝히고, 아래 SENS_WINDOWS 전체 표를 같이 보인다.
#   llama  25-32: 모호 − 명확 차이가 나타나는 구간 (13-24층은 모든 질문이 이미 한쪽으로 기움)
#   kanana 21-26: 한국어 토큰으로 바뀌기(27층) 전 구간 (13-20층은 모든 질문이 아직 반반)
MAIN_WINDOW = {"llama": (25, 32), "kanana": (21, 26)}
SENS_WINDOWS = {"llama": [(13, 24), (25, 28), (29, 32), (25, 32)],
                "kanana": [(13, 20), (21, 26), (27, 32), (21, 27)]}
DEFAULT_FRAC = (0.65, 0.85)   # 위 표에 없는 모델: 전체 층의 65% ~ 85%
THRESHOLDS = (0.3, 0.5, 0.7)


# ───────────────────────── 공통 ─────────────────────────
def load_prompts():
    return [json.loads(l) for l in open(paths.PROMPTS, encoding="utf-8")]


def hidden_path(key):
    return CACHE / f"{key}_hidden.npy"


def lens_path(key):
    return OUT / f"lens_{key}.csv"


def is_hangul(ch):
    return "가" <= ch <= "힣" or "ᄀ" <= ch <= "ᇿ" or "㄰" <= ch <= "㆏"


def script_masks(tok, vocab_size):
    """어휘의 각 토큰이 한글을 담는지, 라틴 글자만 담는지 표시한다.
    한글 한 글자가 여러 바이트 토큰으로 쪼개진 조각은 어느 쪽에도 넣지 않는다(한글 확률을 낮게 잡는 쪽으로 보수적)."""
    hangul = np.zeros(vocab_size, bool)
    latin = np.zeros(vocab_size, bool)
    for i in range(min(vocab_size, len(tok))):
        s = tok.decode([i])
        if any(is_hangul(c) for c in s):
            hangul[i] = True
        elif any(c.isascii() and c.isalpha() for c in s) and all(
                (c.isascii() and (c.isalpha() or not c.isalnum())) or unicodedata.category(c).startswith("Z")
                for c in s):
            latin[i] = True
    return hangul, latin


def word_token_ids(tok):
    """WORDS의 각 묶음을 토큰 번호 목록으로 바꾼다.
    단어가 여러 토큰으로 쪼개지면 첫 토큰을 쓰되, 그 조각이 한 글자뿐이면 뺀다
    (예: "아직" → "아"+"직"이면 "아"는 "아 맞다"에도 쓰이므로 제외). 단어 자체가 한 글자("네", "예")면 그대로 쓴다.
    두 묶음에 같이 들어간 토큰은 양쪽에서 뺀다."""
    ids = {}
    for g, words in WORDS.items():
        found = set()
        for w in words:
            for v in (w, " " + w):
                t = tok(v, add_special_tokens=False).input_ids
                if not t:
                    continue
                piece = tok.decode([t[0]]).strip()
                if piece == w or len(piece) >= 2:
                    found.add(t[0])
        ids[g] = found
    for g in ids:
        others = set().union(*(ids[h] for h in ids if h != g))
        ids[g] = sorted(ids[g] - others)
    return ids


def final_norm(model):
    for path in ("model.norm", "transformer.ln_f", "model.final_layernorm"):
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            return obj
        except AttributeError:
            continue
    raise RuntimeError("마지막 정규화 층을 찾지 못했습니다")


# ───────────────────────── extract (GPU) ─────────────────────────
def extract(key, model=None, tok=None, device=None, random_init=False):
    """답이 시작되는 위치(마지막 입력 토큰)의 층별 표현과 로짓 렌즈 기록을 저장한다.
    random_init=True면 같은 구조 · 같은 토크나이저에 학습 안 된 무작위 가중치를 쓴다(행동 탐침의 대조군, 이름 <모델>_random).
    model/tok를 넘기면 그걸 쓴다(시험용)."""
    import torch

    P = load_prompts()
    base, key = key, key + ("_random" if random_init else "")
    if hidden_path(key).exists() and lens_path(key).exists():
        print(f"{key}: 저장된 결과 사용 → {hidden_path(key)}")
        return
    if model is None:
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        assert torch.cuda.is_available(), "GPU 런타임이 아닙니다."
        name = HF_MODELS[base]
        tok = AutoTokenizer.from_pretrained(name)
        if random_init:
            torch.manual_seed(SEED)
            model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(name), dtype=torch.bfloat16)
            model = model.to("cuda").eval()
        else:
            model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map="cuda").eval()
    device = device or next(model.parameters()).device
    norm, head = final_norm(model), model.get_output_embeddings()
    hangul, latin = script_masks(tok, head.weight.shape[0])
    m_h = torch.tensor(hangul, device=device)
    m_l = torch.tensor(latin, device=device)
    groups = word_token_ids(tok)
    print(f"{key}: 예/아니요 토큰 = " + ", ".join(f"{g}: {[tok.decode([i]) for i in v]}" for g, v in groups.items()))
    g_idx = {g: torch.tensor(v, device=device, dtype=torch.long) for g, v in groups.items()}

    H, lens = None, []
    with torch.no_grad():
        for n, p in enumerate(P):
            text = tok.apply_chat_template(p["messages"], tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)       # 답 생성 때와 같은 입력
            ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
            hs = model(ids, output_hidden_states=True).hidden_states   # (층 수 + 1)개, 0 = 임베딩
            last = torch.stack([h[0, -1] for h in hs])                  # [L+1, d]
            if H is None:
                H = np.zeros((len(P), *last.shape), np.float16)
            H[n] = last.float().cpu().numpy()
            # 로짓 렌즈: 중간층에는 마지막 정규화를 씌워 어휘로 읽는다. 마지막 층은 이미 정규화돼 있다.
            x = torch.cat([norm(last[:-1]), last[-1:]]).to(head.weight.dtype)
            prob = torch.softmax(head(x).float(), -1)
            ph, pl = prob[:, m_h].sum(-1), prob[:, m_l].sum(-1)
            pg = {g: prob[:, i].sum(-1) for g, i in g_idx.items()}
            top = prob.argmax(-1)
            for layer in range(1, last.shape[0]):
                lens.append((p["pid"], layer, ph[layer].item(), pl[layer].item(),
                             *(pg[g][layer].item() for g in WORDS), tok.decode([top[layer].item()])))
            if (n + 1) % 60 == 0 or n + 1 == len(P):
                print(f"{key}: {n + 1}/{len(P)}")
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(hidden_path(key), H)
    pd.DataFrame(lens, columns=["pid", "layer", "p_hangul", "p_latin", *[f"p_{g}" for g in WORDS], "top1"]).to_csv(
        lens_path(key), index=False, encoding="utf-8-sig")
    print(f"{key}: 저장 → {hidden_path(key)} {H.shape}, {lens_path(key)}")
    import gc
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ───────────────────────── analyze (CPU) ─────────────────────────
def _meta(key):
    P = load_prompts()
    meta = pd.DataFrame([{k: p[k] for k in ("pid", "item", "lang", "order", "cond", "question")} for p in P])
    j = pd.read_csv(paths.JUDGMENT_FILE)
    j = j[j.model == key][["pid", "label", "is_aware"]]
    return meta.merge(j, on="pid", how="left")


def _probe(C=0.05, pca=None, balanced=False):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    steps = [StandardScaler()]
    if pca:
        steps.append(PCA(pca, svd_solver="randomized", random_state=SEED))
    steps.append(LogisticRegression(C=C, max_iter=3000, class_weight="balanced" if balanced else None))
    return make_pipeline(*steps)


def _oof(X, y, groups, make, folds=5):
    """문항 단위 교차검증으로 모든 표본의 '학습에 안 쓰인' 예측 확률을 낸다."""
    from sklearn.model_selection import GroupKFold
    p = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=folds).split(X, y, groups):
        p[te] = make().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return p


def _auc(y, p):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan


WEIGH = 0.5   # 중간층 평균 균형이 이 값 이상이면 '저울질했다'로 본다 (0.5비트 ≈ 적은 쪽 답 확률이 11% 이상)


def _balance(py, pn):
    """예/아니요 균형: 두 확률만 놓고 본 이진 엔트로피(비트). 0 = 한쪽 확신, 1 = 반반. 두 확률 합이 너무 작으면 비움."""
    tot = py + pn
    q = np.clip(np.where(tot > 1e-6, py / np.maximum(tot, 1e-12), np.nan), 1e-9, 1 - 1e-9)
    return -(q * np.log2(q) + (1 - q) * np.log2(1 - q))


def _ratio(num, den):
    return num.sum() / den.sum() if den.sum() else np.nan


def _boot_diff(ko, en, fn, n=5000, seed=SEED):
    """문항 단위 부트스트랩: 한·영 모두 있는 문항을 다시 뽑아 fn(한) − fn(영)의 95% 구간을 낸다."""
    rng = np.random.default_rng(seed)
    items = ko.index.intersection(en.index)
    k, e = ko.loc[items], en.loc[items]
    point = fn(k) - fn(e)
    diffs = []
    for _ in range(n):
        b = rng.integers(0, len(items), len(items))
        diffs.append(fn(k.iloc[b]) - fn(e.iloc[b]))
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    return point, lo, hi


def _sum(df, groups):
    cols = [f"p_{g}" for g in groups if f"p_{g}" in df]
    return df[cols].sum(axis=1)


def _excess_table(lens, key, windows, thresholds=THRESHOLDS, n_boot=2000, seed=SEED):
    """층 범위 × 기준마다: 모호 질문 저울질 비율 − 명확 질문 저울질 비율 (한 · 영), 한−영 차이, 문항 단위 부트스트랩 95% 구간."""
    rng = np.random.default_rng(seed)
    rows = []
    for lo, hi in windows:
        m = lens[lens.layer.between(lo, hi)].groupby(["pid", "item", "lang", "kind"]).balance.mean().reset_index()
        if m.empty:
            continue
        m["amb"] = m.kind == "ambiguous"
        for th in thresholds:
            m["w"] = m.balance >= th
            g = m.groupby(["lang", "item", "amb"]).w.agg(["sum", "count"]).unstack("amb").fillna(0)
            g = g[[("sum", False), ("sum", True), ("count", False), ("count", True)]]
            items = sorted(set(g.loc["ko"].index) & set(g.loc["en"].index))
            A = {l: g.loc[l].loc[items].values for l in ("ko", "en")}
            ex = lambda a, idx: (lambda t: t[1] / t[3] - t[0] / t[2])(a[idx].sum(0))
            allidx = np.arange(len(items))
            boots = rng.integers(0, len(items), (n_boot, len(items)))
            bk = np.array([ex(A["ko"], b) for b in boots])
            be = np.array([ex(A["en"], b) for b in boots])
            pk, pe = ex(A["ko"], allidx), ex(A["en"], allidx)
            (kl, kh), (el, eh), (dl, dh) = (np.percentile(x, [2.5, 97.5]) for x in (bk, be, bk - be))
            rows.append(dict(model=key, layers=f"{lo}-{hi}", thresh=th,
                             ko=pk, ko_lo=kl, ko_hi=kh, en=pe, en_lo=el, en_hi=eh,
                             ko_minus_en=pk - pe, diff_lo=dl, diff_hi=dh, diff_significant=not (dl <= 0 <= dh)))
    return pd.DataFrame(rows)


def analyze(key, n_perm=100, every=2, probe=True):
    """probe=False면 행동 탐침을 다시 계산하지 않고 저장된 probe_behavior_<모델>.csv를 읽는다(순열 검정이 오래 걸려서)."""
    meta = _meta(key)
    lens = pd.read_csv(lens_path(key)).merge(meta, on="pid")
    if "p_a_ko" not in lens:
        print(f"주의: {lens_path(key).name}에 '아' 토큰 열이 없습니다. 옛 형식이라 한국어 아니요 확률이 빠집니다 → 다시 extract 하세요.")
    n_layer = int(lens.layer.max())
    lo, hi = MAIN_WINDOW.get(key, (round(DEFAULT_FRAC[0] * n_layer), round(DEFAULT_FRAC[1] * n_layer)))
    lens["p_yes"] = _sum(lens, YES_GROUPS)
    lens["p_no"] = _sum(lens, NO_GROUPS)
    lens["p_yesno"] = lens.p_yes + lens.p_no
    lens["ko_share"] = np.where(lens.p_yesno > 1e-6,
                                _sum(lens, KO_GROUPS) / lens.p_yesno.clip(lower=1e-12), np.nan)
    lens["balance"] = _balance(lens.p_yes.values, lens.p_no.values)
    lens["kind"] = np.where(lens.cond == "ambiguous", "ambiguous", "clear")

    # L1. 결정 언어 + 전체 글자 확률
    L = (lens.groupby(["lang", "layer"])
         .agg(p_yesno=("p_yesno", "mean"), ko_share_of_yesno=("ko_share", "mean"),
              p_hangul=("p_hangul", "mean"), p_latin=("p_latin", "mean"))
         .reset_index().assign(model=key))
    # L2. 저울질 곡선
    W = lens.groupby(["lang", "kind", "layer"]).balance.mean().reset_index().assign(model=key)

    # C. 속(중간층 평균 균형) vs 답(판정)
    mid = lens[lens.layer.between(lo, hi)].groupby("pid").balance.mean().rename("mid_balance")
    fin = lens[lens.layer == n_layer].set_index("pid").balance.rename("final_balance")
    d = meta.set_index("pid").join(mid).join(fin).reset_index()
    d = d[d.label.notna() & (d.label != FAIL)].copy()
    d["amb"] = (d.cond == "ambiguous").astype(int)
    d["weighed"] = (d.mid_balance >= WEIGH).astype(float).where(d.mid_balance.notna())
    d["said"] = d.label.isin(AWARE).astype(int)
    d["weighed_not_said"] = ((d.weighed == 1) & (d.said == 0)).astype(float).where(d.weighed.notna())
    rows_c, per_item = [], {}
    for lang in ("ko", "en"):
        a = d[(d.lang == lang) & (d.amb == 1)]
        c = d[(d.lang == lang) & (d.amb == 0)]
        rows_c.append(dict(
            model=key, lang=lang, mid_layers=f"{lo}-{hi}", n_amb=len(a), n_clear=len(c),
            said=a.said.mean(),                                     # 답에서 모호함을 알아챈 비율 (본 결과의 인지율)
            weighed_amb=a.weighed.mean(), weighed_clear=c.weighed.mean(),
            weighed_excess=a.weighed.mean() - c.weighed.mean(),     # 모호 질문에서 더 저울질한 만큼
            weighed_not_said=a.weighed_not_said.mean(),             # 저울질했는데 답에서는 놓침 (모호 질문 중 비율)
            missed_given_weighed=1 - a[a.weighed == 1].said.mean() if (a.weighed == 1).any() else np.nan,
            mid_balance_amb=a.mid_balance.mean(), mid_balance_clear=c.mid_balance.mean(),
            final_balance_amb=a.final_balance.mean(),
            mid_balance_when_said=a[a.said == 1].mid_balance.mean(),
            mid_balance_when_missed=a[a.said == 0].mid_balance.mean()))
        g = pd.DataFrame({
            "amb_n": a.groupby("item").weighed.count(), "said": a.groupby("item").said.sum(),
            "w_amb": a.groupby("item").weighed.sum(), "wns": a.groupby("item").weighed_not_said.sum(),
            "clear_n": c.groupby("item").weighed.count(), "w_clear": c.groupby("item").weighed.sum()}).fillna(0)
        per_item[lang] = g
    C = pd.DataFrame(rows_c)
    tests = {"said": lambda g: _ratio(g.said, g.amb_n),
             "weighed_excess": lambda g: _ratio(g.w_amb, g.amb_n) - _ratio(g.w_clear, g.clear_n),
             "weighed_not_said": lambda g: _ratio(g.wns, g.amb_n)}
    for name, fn in tests.items():
        pt, lo_, hi_ = _boot_diff(per_item["ko"], per_item["en"], fn)
        C[f"{name}_ko_minus_en"], C[f"{name}_ci_lo"], C[f"{name}_ci_hi"] = pt, lo_, hi_
        C[f"{name}_significant"] = not (lo_ <= 0 <= hi_)

    # S. 층 범위 × 기준 민감도 표 (부록에는 이 표 전체를 보인다)
    #    본 결과의 인지율과 같은 기준으로, 판정 불가인 답(질문을 되풀이한 답)의 프롬프트는 뺀다 (C · R 표와도 같은 기준)
    valid = lens[lens.label.notna() & (lens.label != FAIL)]
    S = _excess_table(valid, key, SENS_WINDOWS.get(key, [(lo, hi)]))
    # R. 모호 질문만 놓고 본 저울질 비율: 알아챈 답 vs 놓친 답 (기준 WEIGH, 층 범위마다)
    rows_r = []
    lv = lens[lens.label.notna() & (lens.label != FAIL)]
    for wlo, whi in SENS_WINDOWS.get(key, [(lo, hi)]):
        m = lv[lv.layer.between(wlo, whi)].groupby(["pid", "lang", "kind", "label"]).balance.mean().reset_index()
        m["w"] = m.balance >= WEIGH
        m["said"] = m.label.isin(AWARE)
        for lang in ("ko", "en"):
            x = m[m.lang == lang]
            a = x[x.kind == "ambiguous"]
            rows_r.append(dict(model=key, layers=f"{wlo}-{whi}", lang=lang,
                               weighed_amb=a.w.mean(), weighed_clear=x[x.kind == "clear"].w.mean(),
                               weighed_when_said=a[a.said].w.mean(), n_said=int(a.said.sum()),
                               weighed_when_missed=a[~a.said].w.mean(), n_missed=int((~a.said).sum())))
    Rt = pd.DataFrame(rows_r)

    # B. 행동 탐침 (층별 표현이 있을 때만)
    B = None
    saved_b = OUT / f"probe_behavior_{key}.csv"
    if not probe and saved_b.exists():
        B = pd.read_csv(saved_b)
        print(f"{key} B: 저장된 행동 탐침 결과 사용 → {saved_b.name}")
    elif probe and hidden_path(key).exists():
        H = np.load(hidden_path(key), mmap_mode="r")
        idx = d[d.amb == 1].pid.values                     # pid = 행 번호
        Xall = np.asarray(H[idx], dtype=np.float32)        # [n, L+1, dim]
        yb = d[d.amb == 1].said.values
        gb = d[d.amb == 1].item.values
        lang_b = d[d.amb == 1].lang.values
        make_b = lambda: _probe(C=0.1, pca=32, balanced=True)
        layers = list(range(1, Xall.shape[1]))
        rows_b = []
        for layer in layers:
            p = _oof(Xall[:, layer], yb, gb, make_b)
            rows_b.append(dict(model=key, layer=layer, n=len(yb), n_aware=int(yb.sum()), auc=_auc(yb, p),
                               auc_ko=_auc(yb[lang_b == "ko"], p[lang_b == "ko"]),
                               auc_en=_auc(yb[lang_b == "en"], p[lang_b == "en"])))
        B = pd.DataFrame(rows_b)
        # 비교 기준: 모델 없이 프롬프트 글자(대화 전체, 글자 n-gram)만으로 같은 분류기를 돌린 AUC.
        # 문항 유형 · 형식 · 길이 같은 겉모양만으로도 답을 어느 정도 맞힐 수 있어서, 층별 AUC는 이 선보다 높아야 의미가 있다.
        from sklearn.feature_extraction.text import CountVectorizer
        P = load_prompts()
        txt = [" ".join(m["content"] for m in P[i]["messages"]) for i in idx]
        Xt = CountVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=2).fit_transform(txt).toarray().astype(np.float32)
        pt = _oof(Xt, yb, gb, make_b)
        # 대조군: 같은 구조에 무작위 가중치인 모델의 층별 AUC (있으면). 학습된 모델이 이것보다 높아야 '학습으로 생긴 신호'다.
        if hidden_path(key + "_random").exists():
            Hr = np.load(hidden_path(key + "_random"), mmap_mode="r")
            Xr = np.asarray(Hr[idx], dtype=np.float32)
            B["random_init_auc"] = [_auc(yb, _oof(Xr[:, l], yb, gb, make_b)) for l in layers]
        B["text_baseline_auc"] = _auc(yb, pt)
        B["text_baseline_auc_ko"] = _auc(yb[lang_b == "ko"], pt[lang_b == "ko"])
        B["text_baseline_auc_en"] = _auc(yb[lang_b == "en"], pt[lang_b == "en"])
        # 순열 검정: 정답을 섞었을 때 '여러 층 중 최고 AUC'가 실제 이상으로 나오는 비율 (층을 고른 효과까지 반영)
        rng = np.random.default_rng(SEED)
        perm_layers = layers[::every]
        real_max = B[B.layer.isin(perm_layers)].auc.max()
        null_max = []
        for _ in range(n_perm):
            ys = rng.permutation(yb)
            null_max.append(max(_auc(ys, _oof(Xall[:, l], ys, gb, make_b)) for l in perm_layers))
        B["perm_p_max_auc"] = (1 + sum(m >= real_max for m in null_max)) / (1 + n_perm)
        print(f"{key} B: 알아챈 답 {yb.sum()}/{len(yb)}, 최고 AUC {real_max:.3f} "
              f"(글자만 {B.text_baseline_auc.iloc[0]:.3f}), 순열 p = {B.perm_p_max_auc.iloc[0]:.3f}")

    OUT.mkdir(parents=True, exist_ok=True)
    L.to_csv(OUT / f"lens_language_{key}.csv", index=False)
    W.to_csv(OUT / f"lens_balance_{key}.csv", index=False)
    C.to_csv(OUT / f"inside_vs_said_{key}.csv", index=False)
    S.to_csv(OUT / f"sensitivity_ci_{key}.csv", index=False)
    Rt.to_csv(OUT / f"weighed_rates_{key}.csv", index=False)
    d[["pid", "item", "lang", "order", "cond", "label", "said", "mid_balance", "final_balance", "weighed"]].to_csv(
        OUT / f"per_prompt_{key}.csv", index=False, encoding="utf-8-sig")
    if B is not None and probe:
        B.to_csv(saved_b, index=False)
    return dict(L=L, W=W, C=C, S=S, R=Rt, B=B, mid=(lo, hi))


def plot(results):
    """모델마다 한 줄: 결정 언어 / 저울질 곡선 / 속 vs 답 / 행동 탐침. (그림 글자는 영어: 코랩 기본 글꼴에 한글이 없어서)"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = list(results)
    fig, ax = plt.subplots(len(keys), 4, figsize=(19, 3.8 * len(keys)), squeeze=False)
    col = {"ko": "#d1495b", "en": "#2e86ab"}
    for r, key in enumerate(keys):
        R = results[key]
        lo, hi = R["mid"]
        a = ax[r, 0]
        for lang in ("ko", "en"):
            x = R["L"][R["L"].lang == lang]
            a.plot(x.layer, x.ko_share_of_yesno, color=col[lang], label=f"{lang} prompt")
        a.axvspan(lo, hi, color="gray", alpha=.1)
        a.set(title=f"{key}: Korean share of yes/no mass\n(0 = English Yes/No, 1 = Korean ne/aniyo)",
              xlabel="layer", ylim=(-0.02, 1.02))
        a.legend(fontsize=8)
        a = ax[r, 1]
        for lang in ("ko", "en"):
            for kind, ls in (("ambiguous", "-"), ("clear", ":")):
                x = R["W"][(R["W"].lang == lang) & (R["W"].kind == kind)]
                a.plot(x.layer, x.balance, color=col[lang], ls=ls, label=f"{lang} {kind}")
        a.axvspan(lo, hi, color="gray", alpha=.1)
        a.set(title=f"{key}: yes/no balance (1 = 50:50, 0 = one-sided)", xlabel="layer", ylim=(0, 1.02))
        a.legend(fontsize=8)
        a = ax[r, 2]
        C = R["C"].set_index("lang")
        names = ["said", "weighed_amb", "weighed_clear", "weighed_not_said"]
        labels = ["aware in reply", "weighed (ambiguous)", "weighed (clear)", "weighed but\nnot aware"]
        xs = np.arange(len(names))
        for j, lang in enumerate(("ko", "en")):
            a.bar(xs + (j - .5) * .38, [C.loc[lang, n] for n in names], .38, color=col[lang], label=lang)
        a.set_xticks(xs, labels, fontsize=8)
        a.set(title=f"{key}: inside (layers {lo}-{hi}) vs reply", ylim=(0, 1))
        a.legend(fontsize=8)
        a = ax[r, 3]
        B = R["B"]
        if B is not None:
            a.plot(B.layer, B.auc, color="k", label="both")
            a.plot(B.layer, B.auc_ko, color=col["ko"], alpha=.6, label="ko")
            a.plot(B.layer, B.auc_en, color=col["en"], alpha=.6, label="en")
            a.axhline(0.5, color="gray", lw=.8)
            a.axhline(B.text_baseline_auc.iloc[0], color="k", ls=":", lw=1, label="prompt text only")
            if "random_init_auc" in B:
                a.plot(B.layer, B.random_init_auc, color="gray", ls="--", label="random-weight model")
            a.set(title=f"{key}: hidden state predicts aware reply? (AUC)\n"
                        f"n_aware={B.n_aware.iloc[0]}/{B.n.iloc[0]}, perm p={B.perm_p_max_auc.iloc[0]:.2f}",
                  xlabel="layer", ylim=(0.3, 1.0))
            a.legend(fontsize=8)
        else:
            a.axis("off")
    fig.tight_layout()
    out = OUT / f"layer_probe_{'_'.join(keys)}.png"
    fig.savefig(out, dpi=130)
    print(f"그림 → {out}")
    return out


def report(res):
    for k, R in res.items():
        C = R["C"]
        print(f"\n[{k}] 층 {C.mid_layers.iloc[0]} 기준 (저울질 = 층 평균 균형 ≥ {WEIGH})")
        print(C[["lang", "n_amb", "said", "weighed_amb", "weighed_clear", "weighed_not_said",
                 "mid_balance_when_said", "mid_balance_when_missed"]].round(3).to_string(index=False))
        c = C.iloc[0]
        for name in ("said", "weighed_excess", "weighed_not_said"):
            star = " (유의)" if c[f"{name}_significant"] else ""
            print(f"  한−영 {name}: {c[f'{name}_ko_minus_en']:+.3f} "
                  f"[{c[f'{name}_ci_lo']:+.3f}, {c[f'{name}_ci_hi']:+.3f}]{star}")
        f = lambda p, lo, hi: f"{p:+.2f} [{lo:+.2f}, {hi:+.2f}]" + ("*" if not (lo <= 0 <= hi) else " ")
        print("  층 범위 × 기준별 모호−명확 저울질 차이 (* = 95% 구간이 0을 포함하지 않음)")
        for _, r in R["S"].iterrows():
            print(f"    층 {r.layers:5s} 기준 {r.thresh}:  한 {f(r.ko, r.ko_lo, r.ko_hi)}  영 {f(r.en, r.en_lo, r.en_hi)}"
                  f"  한−영 {f(r.ko_minus_en, r.diff_lo, r.diff_hi)}")
        print(f"  모호 질문의 저울질 비율 (기준 {WEIGH})")
        for _, r in R["R"].iterrows():
            print(f"    층 {r.layers:5s} {r.lang}: 모호 {r.weighed_amb:.0%}  명확 {r.weighed_clear:.0%}"
                  f"  | 알아챈 답 {r.weighed_when_said:.0%} (n={r.n_said})  놓친 답 {r.weighed_when_missed:.0%} (n={r.n_missed})")


def main(argv):
    if len(argv) < 2 or argv[0] not in ("extract", "analyze"):
        raise SystemExit(__doc__)
    cmd = argv[0]
    rnd = "--random" in argv
    probe = "--no-probe" not in argv
    keys = [a for a in argv[1:] if not a.startswith("--")]
    if cmd == "extract":
        for k in keys:
            extract(k, random_init=rnd)
    else:
        res = {k: analyze(k, probe=probe) for k in keys}
        plot(res)
        report(res)


if __name__ == "__main__":
    main(sys.argv[1:])
