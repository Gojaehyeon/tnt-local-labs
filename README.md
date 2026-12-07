# tnt-local-labs

**Local. Efficient. Open. Personal.**

64GB 노트북에서 프론티어 지능을 돌리는 방법을 연구한다.
We study how to run frontier-class intelligence on a 64GB laptop.

> Intelligence for everyone. Not just access to intelligence, but ownership of it.

## 연구 질문

1. 개인용 맥북에서 프론티어급 지능을 구현할 수 있을까?
2. 남는 스마트폰의 메모리와 연산 능력을 합칠 수 있을까?
3. 공개 모델을 분해하고 압축해 더 효율적인 모델을 만들 수 있을까?
4. Transformer보다 효율적인 지능 구조가 존재할까?
5. AI를 연구 대상으로 삼으면서 동시에 연구 도구로 활용할 수 있을까?

## 구조

```
journal/        연구 일지 Day_NNN.md (원문 한국어)
experiments/    NNN-이름/  코드 · README(가설·방법·결과·한계) · 그림 · 재현 명령
notes/          논문 읽기 메모
lab.toml        장비·버전 (모든 결과에 이 환경을 명시한다)
```

## 실험 목록

| # | 이름 | 상태 | 한 줄 결과 |
|---|---|---|---|
| 001 | [Tiny GPT from scratch](experiments/001-tinygpt/) | 완료 | 84만 파라미터, 84초 학습, 손실 4.17→1.63. 모음·구두점 군집과 단어 첫 글자 참조 헤드가 저절로 생김 |
| 002 | [Grokking 재현](experiments/002-grokking/) | 완료 | (a+b) mod 97. 암기 200스텝 → 일반화 28,100스텝(140배 뒤). weight decay 0이면 3만 스텝에도 일반화 없음 |
| 003 | Intelligence per Gigabyte | 예정 | Qwen4-35B-A3B 양자화 비트별 에이전트 코딩 성능 |

## 규칙

- 결과 숫자는 **같은 하네스로 잰 것끼리만** 비교한다. 벤더 자체 발표와 독립 측정을 섞지 않는다.
- 실패한 실험도 폴더로 남긴다.
- 모든 결과 파일에 `lab.toml`의 장비·버전·커밋 해시를 적는다.
- 사람이 방향·가설·승인·해석·책임을 맡고, AI가 조사·유도·코드·실행·분석·비판을 맡는다. 여러 AI가 동의해도 증거가 아니다.

## 이름 규칙

- 실험: `NNN-짧은-이름` (세 자리, 영문 소문자, 하이픈)
- 우리가 만든 모델·팩·체크포인트: **`tnt-`** 접두사. 예 `tnt-tinygpt-1m`, `tnt-qwen4-35b-a3b-iq3`
- 일지: `journal/Day_NNN.md`

## 만져보기 (로컬 UI)

```bash
source .venv/bin/activate && python lab_ui.py   # → http://127.0.0.1:7860
```

탭 1 Grokking 학습을 숫자 바꿔 가며 실시간으로 · 탭 2 학습된 모델에 a+b 묻기, 어텐션, 임베딩 푸리에 스펙트럼 · 탭 3 Tiny GPT 생성.

## 환경

`lab.toml` 참조. 실험 공용 가상환경은 저장소 루트의 `.venv` (uv, Python 3.12, MLX).

```bash
cd ~/develop/tnt-local-labs && source .venv/bin/activate
cd experiments/001-tinygpt && python train.py 2000 && python inspect_model.py
```
