# interp/ — [부록 · 예비] 층별 분석

모델이 모호함을 놓칠 때 **속(중간층)에서도 한쪽만 봤는지, 두 답을 저울질하다가 마지막에 단정했는지**, 그리고 그게 **한국어와 영어에서 다른지** 봅니다. 본 결과(results/)와는 따로 둔 예비 실험입니다.

| 파일 | 내용 |
|---|---|
| `layer_probe.py` | 추출(GPU) · 분석(CPU) 스크립트. 방법과 한계는 파일 맨 위 설명 참고 |
| `run_interp.ipynb` | 코랩에서 위 스크립트를 차례로 실행 |

```bash
python interp/layer_probe.py extract llama kanana            # 층별 표현 + 로짓 렌즈 (GPU)
python interp/layer_probe.py extract llama kanana --random   # 대조군: 같은 구조, 무작위 가중치
python interp/layer_probe.py analyze llama kanana            # 분석 + 그림 (모델당 약 45분)
python interp/layer_probe.py analyze llama kanana --no-probe # 행동 탐침은 저장된 결과 재사용 (몇 분)
```

결과는 `results/interp/`에 저장됩니다. 층별 표현(`results/interp/cache/`, 모델당 약 300MB)은 git에 올리지 않습니다.
Llama와 Kanana를 쓰는 이유: 구조와 토크나이저가 같고 학습 언어만 달라서, 한·영 차이를 학습 언어와 연결해 볼 수 있습니다.

예/아니요 토큰 묶음에는 공백 없는 "아니요/아뇨/아직"의 첫 토큰 "아"가 들어갑니다. 이걸 빼면 한국어 아니요 확률이 크게 빠집니다(자세한 내용은 `layer_probe.py` 맨 위 설명).
