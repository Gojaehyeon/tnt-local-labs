# 002 · Grokking 재현

- 날짜: 2026-12-07
- 환경: M4 Max 64GB, MLX 0.32.5 (`lab.toml`)
- 일지: [journal/Day_001.md](../../journal/Day_001.md) §7, §11.B
- 선행: Power et al. 2022 ([arXiv 2201.02177](https://arxiv.org/abs/2201.02177)), Nanda et al. 2023 ([arXiv 2301.05217](https://arxiv.org/abs/2301.05217))

## 가설

작은 Transformer에 `(a+b) mod 97`을 30%만 보여주면, 학습 데이터는 금방 암기(100%)하지만 나머지 70%는 한참 동안 못 맞히다가 어느 순간 갑자기 일반화한다. weight decay가 없으면 일반화가 오지 않는다.

## 방법

- 1층 Transformer, LayerNorm 없음. d_model 128, 4헤드, FFN 512. 파라미터 약 20만.
- 입력 `[a, b, '=']`, `'='` 자리에서 답 예측. 어휘 98.
- 9,409쌍 중 30%(2,822쌍) 학습, 70% 검증. 전체 배치, AdamW lr 1e-3 β=(0.9, 0.98), 30,000스텝, seed 0.
- 변수: weight decay 1.0(가설) vs 0(대조).

```bash
source ../../.venv/bin/activate
python train.py 30000 1.0 && python train.py 30000 0 && python plot.py
```

## 결과

| | wd = 1.0 | wd = 0 |
|---|---|---|
| 암기 완료 (train ≥ 99%) | step 200 | step 200 |
| 일반화 (test ≥ 95%) | **step 28,100** | 30,000스텝까지 없음 |
| 최종 test 정확도 | 100.0% | 3.9% |
| 최종 test 손실 | 0.007 | 206 (계속 상승) |
| 시간 | 172초 | 173초 |

![](fig_grokking.png)

관찰:
- **암기와 일반화 사이 140배.** 200스텝에 train 100%, test는 2%에 머물다 1만 스텝 뒤 서서히 오르기 시작해 2만 8천에서 95%를 넘고 3만에서 100%.
- **wd=1에서 test 손실은 먼저 올라갔다**(1.5 → 36). 암기 중에는 틀린 답에 확신이 커진다. 그 뒤 수만 스텝에 걸쳐 내려온다.
- **wd=0은 test 손실이 206까지 계속 올라간다.** 암기 회로가 더 뾰족해질 뿐 일반화 회로로 넘어가지 않는다. weight decay가 "같은 train 손실이면 가중치가 작은 해"를 고르게 하고, 그 해가 일반화 해라는 것이 Nanda의 설명.
- train 손실의 톱니 모양 스파이크는 Thilak et al. 2022가 "slingshot"이라 부른 현상. Adam에서 가중치 norm이 커지면 생긴다. wd=0에서 훨씬 크고 잦다.

## 한계

- seed 1개, 1회 실행. 001에서 본 대로 ±수천 스텝은 노이즈로 봐야 한다.
- 일반화 시점은 train 비율·wd·lr에 민감하다. 30% 외 비율은 안 해봤다.
- 내부 회로(푸리에 특징)는 아직 안 봤다. 일지 §7의 "모듈러 덧셈에서 푸리에 구조" 확인이 다음.

## 다음

- 학습 비율 20/30/40/50%에서 일반화 시점 비교
- seed 3개 반복
- 임베딩 가중치를 푸리에 변환해 주파수 몇 개만 쓰는지 확인 (Nanda 재현의 핵심)
- weight decay 0.1, 0.3, 3.0 스윕

## 산출물

- `tnt-grok-mod97-wd1.safetensors` — 일반화된 모델. 우리 첫 `tnt-` 체크포인트.
- `run_wd1.json`, `run_wd0.json` — 100스텝마다 train/test 손실·정확도.
