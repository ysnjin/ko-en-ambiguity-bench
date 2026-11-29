# ko-en-ambiguity-bench

**한·영 공통 모호함에 대한 LLM의 인지 능력 평가**
*Do LLMs notice ambiguity that exists equally in Korean and English?*

[한국어](#한국어) · [English](#english)

---

## 한국어

### 무엇인가

한국어와 영어에서 **똑같이 모호한** 질문에 LLM이 모호함을 알아채는지 재는 벤치마크입니다.
모델이 두 경우를 다 말하거나 되물으면 모호함을 **인지**한 것으로 봅니다.

- **벤치마크 데이터:** 90문항 → 프롬프트 1,080개 (한·영 × 순서 2 × 질문 3)
- **판독기:** Claude Sonnet 5.5로 답을 라벨 7종(모호) / 3종(명확)으로 채점하고, 사람 판정 144건으로 검증
- **측정:** 학습 언어와 규모가 다른 모델 6개

| 유형 | 한국어 예 | 영어 예 |
|---|---|---|
| 지시 모호성 | 그거 주문했나? | did you order it? |
| 수식 범위 모호성 | 검은 셔츠랑 바지 주문했나? | did you order the black shirt and pants? |
| 부사어 모호성 | 지아는 어제 민수가 추천한 영화 봤나? | Did Jia watch the movie Minsu recommended yesterday? |

### 결과 (판독기 판정 6,480건, %)

| 모델 | 명확 질문 정답률 (한 / 영) | 모호함 인지율 (한 / 영) | 제대로 읽은 대화에서의 인지율 (한 / 영) |
|---|---|---|---|
| Qwen3 8B | 83.9 / 91.9 | 9.4 / 21.7 | 12.3 / 23.2 |
| Llama 3.1 8B | 78.1 / 88.9 | 6.7 / 8.9 | 8.8 / 8.5 |
| Kanana 1.5 8B | 86.4 / 85.8 | 16.1 / 5.6 | 18.9 / 7.8 |
| EXAONE 3.5 7.8B | 84.7 / 78.9 | 42.2 / 17.8 | 53.6 / 18.3 |
| K-EXAONE 2.5 | 99.7 / 93.9 | 62.8 / 59.4 | 62.6 / 62.0 |
| GPT-6.2 sol (참고선) | 99.7 / 99.7 | 75.0 / 71.7 | 74.9 / 71.5 |

1. **8B급 모델은 대화를 읽고도 모호함을 놓칩니다.** 명확 질문은 80%대로 맞히지만 인지율은 대부분 22% 이하입니다.
2. **주로 학습한 언어에서 인지율이 높은 경향이 있습니다.** 한국어 중심 모델(Kanana, EXAONE)은 한국어에서, 다국어 모델 Qwen은 영어에서 더 높습니다. Llama의 한·영 차이는 유의하지 않습니다.
3. **규모가 커지면 인지율이 오르고 언어 간 차이가 줄어듭니다.** EXAONE 7.8B는 24.4%p 차이, K-EXAONE은 3.4%p입니다. 대형 두 모델의 인지율 언어 차이는 유의하지 않습니다.
4. **최근성 편향:** 한쪽으로 단정할 때 여섯 모델 모두 55~70%가 대화에서 마지막에 나온 사실을 고릅니다 (순서와 무관하면 50%). 영어에서 더 강합니다.

언어 차이의 유의성은 같은 문항의 한·영 차이를 문항 단위로 부트스트랩한 95% 신뢰구간이 0을 포함하는지로 봤습니다 (`judge/lang_diff_ci.py` → `results/tables/lang_diff_ci.csv`).

세부 표: `results/tables/` · 판정 기준과 검증: [`docs/judging_rules.md`](docs/judging_rules.md) · 그림: `docs/figures/`

### 판독기 검증

| 비교 | 결과 |
|---|---|
| 사람끼리 (판정자 A·B, α) | 0.727 → 확정 규칙 적용 뒤 0.85 |
| 판독기 대 사람 합의본: 인지 여부 | 99.1% (κ 0.98) |
| 판독기 대 사람 합의본: 라벨 7종 | 90.7% (κ 0.87) |
| 판독기 대 사람 합의본: 명확 질문 | 100% |

### 폴더 구조

```
ko-en-ambiguity-bench/
├─ common/            경로(paths.py), 키 읽기(keys.py)
├─ data/              items.jsonl (90문항), prompts.jsonl (1,080개), README
├─ run/               models.py, run_models.ipynb  ← 모델 6개 답 받기
├─ judge/             판독기와 분석 스크립트, prompts/ (판정 지시문 2개), run_judge.ipynb
├─ results/
│   ├─ replies/       모델별 답 (K-EXAONE 제외)
│   ├─ judgments/     판독기 판정 6,480건
│   ├─ judge_work/    판독기 입력, 사람 판정 표본 계획
│   ├─ human/         판정자 A·B 판정, 합의본, 일치도
│   ├─ tables/        결과표
│   └─ interp/        [부록 · 예비] 층별 분석 결과 요약
├─ interp/            [부록 · 예비] 층별 분석 스크립트와 노트북
└─ docs/              판정 기준, 그림
```

### 실행

모든 경로는 저장소 폴더 기준입니다. 

```bash
pip install -r requirements.txt
cp .env.example .env            # 키 입력 (.env는 git에 올라가지 않음)

# 1) 모델 답 받기 → results/replies/   (공개 모델은 GPU 필요)
python run/models.py qwen llama kanana exaone gpt kexaone

# 2) 판독기 → results/judgments/
python judge/bench_prep.py                                         # 데이터 점검 + 판독기 입력 + 표본 계획
python judge/judge_pipeline.py --pids results/judge_work/gold_sample_plan.csv   # 표본 144건
python judge/make_human_sheet.py                                   # 새 사람 판정 시트 → results/human/new_round/
python judge/judge_pipeline.py                                     # 전체 6,480건

# 3) 검증 · 결과표 (API 비용 없음)
python judge/human_alpha.py
python judge/validate_judge.py --human results/human/human_consensus.csv
python judge/analyze_results.py
python judge/extra_tables.py
python judge/lang_diff_ci.py
```

- **코랩:** `run/run_models.ipynb`, `judge/run_judge.ipynb`를 열면 첫 셀이 저장소를 받아 와 그 폴더에서 실행합니다. 키는 보안 비밀(`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `EXAONE_API_KEY`)에 넣습니다. 마지막 셀에서 결과를 zip으로 받습니다.
- **결과만 다시 만들기:** 저장소에 판정 결과가 들어 있으므로 3)만 돌리면 발표 숫자가 그대로 나옵니다.
- **이어서 실행:** 답 받기와 채점 모두 이미 있는 줄은 건너뜁니다. 처음부터 다시 하려면 `--out`에 새 파일 이름을 주세요.

### 부록 · 예비: 층별 분석 (`interp/`)

Llama 3.1 8B와 Kanana 1.5 8B(구조 · 토크나이저 동일, 학습 언어만 다름)에 같은 1,080개 프롬프트를 넣고, 답의 첫 단어 자리에서 층마다 '네/아니요' 확률을 로짓 렌즈로 읽었습니다.

- 두 모델 모두 중간층에서는 영어 토큰(Yes/No)으로 답을 정하고, 마지막 몇 층에서 한국어로 바뀝니다.
- 두 모델 모두 한국어 모호 질문에서 속으로 더 망설입니다(모호 − 명확, 95% 신뢰구간). Kanana는 그 망설임이 실제 인지와 함께 나타나고, Llama는 망설이고도 한쪽으로 단정합니다.

층 범위를 결과를 본 뒤 정했고 알아챈 답이 적어 예비 관찰입니다. 실행 방법과 한계는 `interp/README.md`, `interp/layer_probe.py` 맨 위 설명에 있습니다.

### 모델

| 키 | 모델 | 실행 |
|---|---|---|
| qwen | Qwen/Qwen3-8B (생각 모드 끔) | GPU |
| llama | meta-llama/Llama-3.1-8B-Instruct | GPU |
| kanana | kakaocorp/kanana-1.5-8b-instruct-2505 | GPU |
| exaone | LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct | GPU (transformers 5.0.0) |
| kexaone | K-EXAONE 2.5 (LG EXAONE API, reasoning_effort=low) | API |
| gpt | gpt-6.2-sol (OpenAI) | API |

공개 모델은 greedy, 최대 150토큰으로 생성했습니다.

### 올리지 않은 것

- **K-EXAONE 답 원문:** EXAONE API 이용 약관에 따라 공개하지 않습니다. 판정 파일과 사람 판정 시트에서도 K-EXAONE 답 본문과 판독기 이유는 지우고 라벨만 남겼습니다. 다시 받으려면 `run/models.py kexaone`을 실행하세요.
- 데이터 생성 코드 (팀 내부용)

### 팀

진영석 · 한현구 · 선인수 · 신예진

연세대학교 공학대학원 · 2026 최신 딥러닝 이론 및 응용 텀 프로젝트

### 라이선스

- 코드: [MIT](LICENSE)
- 데이터·판정·결과 (`data/`, `results/`, `docs/figures/`): [CC BY 4.0](LICENSE-DATA). 출처를 밝히면 자유롭게 쓸 수 있습니다.
- `results/replies/`의 모델 답은 각 모델 제공사의 이용 약관을 따릅니다.

---

## English

### What this is

A benchmark that checks whether LLMs **notice ambiguity** in questions that are ambiguous in the same way in Korean and English.
A reply counts as *aware* when it states both readings or asks the user which one they meant.

- **Data:** 90 items → 1,080 prompts (Korean/English × 2 fact orders × 3 questions: one ambiguous question and two clear control questions)
- **Judge:** Claude Sonnet 5.5 labels each reply (7 labels for ambiguous questions, 3 for clear ones), using JSON-schema-constrained output. It was validated against 144 replies labeled by two human raters.
- **Models:** six models with different training languages and sizes

Ambiguity types: deictic reference ("did you order *it*?"), modifier scope ("the *black* shirt and pants"), and adverbial attachment ("the movie Minsu recommended *yesterday*").

### Results (6,480 judged replies, %)

| Model | Clear-question accuracy (ko / en) | Ambiguity awareness (ko / en) | Awareness when both clear questions were right (ko / en) |
|---|---|---|---|
| Qwen3 8B | 83.9 / 91.9 | 9.4 / 21.7 | 12.3 / 23.2 |
| Llama 3.1 8B | 78.1 / 88.9 | 6.7 / 8.9 | 8.8 / 8.5 |
| Kanana 1.5 8B | 86.4 / 85.8 | 16.1 / 5.6 | 18.9 / 7.8 |
| EXAONE 3.5 7.8B | 84.7 / 78.9 | 42.2 / 17.8 | 53.6 / 18.3 |
| K-EXAONE 2.5 | 99.7 / 93.9 | 62.8 / 59.4 | 62.6 / 62.0 |
| GPT-6.2 sol (reference) | 99.7 / 99.7 | 75.0 / 71.7 | 74.9 / 71.5 |

1. 8B-class models read the dialogue correctly but rarely notice the ambiguity (mostly ≤ 22%).
2. Awareness tends to be higher in the language a model was mainly trained on: Korean-centric models (Kanana, EXAONE) do better in Korean, and the multilingual Qwen does better in English. The gap for Llama is not significant.
3. Larger models are more aware and the language gap shrinks (EXAONE 7.8B: 24.4 pp gap → K-EXAONE: 3.4 pp). For the two large models the awareness gap between languages is not significant.
4. Recency bias: when a model commits to one reading, all six models pick the fact mentioned last 55–70% of the time (50% would mean no order effect). The bias is stronger in English.

Significance of a language gap is judged by a 95% item-level bootstrap confidence interval of the paired Korean−English difference (`judge/lang_diff_ci.py`).

Judge validation: human–human Krippendorff's α 0.727 (0.85 after the rule agreed during adjudication). Judge vs. human consensus: 99.1% on awareness (κ 0.98), 90.7% on all 7 labels (κ 0.87), and 100% on clear questions.

### How to run

All paths are relative to the repository root, and no Google Drive mount is needed. See the Korean section above for the commands, or open `run/run_models.ipynb` and `judge/run_judge.ipynb` (both work locally or in Colab). API keys are read from `.env` or from Colab secrets.

To reproduce the tables without any API cost, run step 3 only (`human_alpha.py`, `validate_judge.py`, `analyze_results.py`, `extra_tables.py`, `lang_diff_ci.py`).

### Appendix (preliminary): layer-wise analysis (`interp/`)

We fed the same 1,080 prompts to Llama 3.1 8B and Kanana 1.5 8B (same architecture and tokenizer, different training languages) and read the yes/no token probabilities at the answer position with the logit lens. Both models settle the answer on English tokens in the middle layers and switch to Korean only in the last few layers. Both hesitate more internally on ambiguous Korean questions; for Kanana this hesitation goes with actually noticing the ambiguity, while Llama hesitates and still commits to one reading. Layer ranges were chosen after seeing the data, so treat this as a preliminary observation. See `interp/README.md`.

### Not included

- Raw K-EXAONE replies, withheld under the EXAONE API terms. Only labels are kept.
- Data generation code (team-internal).

### Team

Youngseok Jin · Hyungu Han · Insu Seon · Yejin Shin

Yonsei University Graduate School of Engineering · 2026 Advanced Deep Learning Theory and Applications term project

### License

- Code: [MIT](LICENSE)
- Data, judgments and results (`data/`, `results/`, `docs/figures/`): [CC BY 4.0](LICENSE-DATA)
- Model replies in `results/replies/` remain subject to each model provider's terms.
