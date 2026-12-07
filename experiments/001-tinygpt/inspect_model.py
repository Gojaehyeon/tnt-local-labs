"""
4단계: 학습된 모델 들여다보기

① 손실 곡선        : 암기(train)와 일반화(val)의 간격
② 어텐션 히트맵    : §5 '각 글자가 앞의 어느 글자를 얼마나 참조했나' (causal이라 삼각형)
③ 임베딩 유사도    : §1 '사과·바나나' 실험을 실제 가중치로. 모음끼리, 대문자끼리 모이는가?
"""
import json
import numpy as np
import mlx.core as mx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["DejaVu Sans", "AppleGothic"]   # 한글 라벨용
plt.rcParams["axes.unicode_minus"] = False
from model import GPT

run = json.load(open("run.json"))
itos = {int(k): v for k, v in run["vocab"].items()}
stoi = {v: k for k, v in itos.items()}
model = GPT(len(itos), **run["cfg"])
model.load_weights("ckpt.safetensors")

# ---------- ① 손실 곡선 ----------
log = run["log"]
steps = [r["step"] for r in log]
plt.figure(figsize=(7, 4))
plt.plot(steps, [r["train"] for r in log], label="train")
plt.plot(steps, [r["val"] for r in log], label="val")
plt.axhline(np.log(len(itos)), ls="--", c="gray", label=f"random = ln(65) = {np.log(65):.2f}")
plt.xlabel("step"); plt.ylabel("cross-entropy loss"); plt.legend(); plt.title("Tiny GPT loss")
plt.tight_layout(); plt.savefig("fig_loss.png", dpi=130)

# ---------- ② 어텐션 히트맵 ----------
text = "First Citizen:\nBefore we proceed"
ids = mx.array([[stoi[c] for c in text]])
_, attns = model(ids, return_attn=True)          # 층마다 (1, head, T, T)
T = len(text)
labels = [c if c != "\n" else "⏎" for c in text]
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
for layer in range(2):                            # 0층과 마지막 층
    L = layer if layer == 0 else len(attns) - 1
    for h in range(4):
        ax = axes[layer, h]
        a = np.array(attns[L][0, h])
        ax.imshow(a, cmap="Blues", vmin=0, vmax=1)
        ax.set_title(f"layer {L}, head {h}")
        ax.set_xticks(range(T)); ax.set_xticklabels(labels, fontsize=6)
        ax.set_yticks(range(T)); ax.set_yticklabels(labels, fontsize=6)
        ax.set_xlabel("참조하는 글자(key)"); ax.set_ylabel("현재 글자(query)")
plt.suptitle("어텐션 가중치: 행=현재 글자, 열=앞의 어느 글자를 봤나 (오른쪽 위는 미래라 0)")
plt.tight_layout(); plt.savefig("fig_attention.png", dpi=110)

# 수치로도: 마지막 층 head 평균에서, 각 글자가 가장 많이 본 앞 글자
a = np.array(attns[-1][0]).mean(0)
print("마지막 층, 각 글자가 자기 자신 외에 가장 강하게 참조한 글자 (상위 8개 자리):")
rows = []
for t in range(1, T):
    row = a[t].copy(); row[t] = 0
    j = int(row.argmax())
    rows.append((row[j], t, j))
for w, t, j in sorted(rows, reverse=True)[:8]:
    print(f"  '{labels[t]}'(자리 {t:2d}) → '{labels[j]}'(자리 {j:2d})  가중치 {w:.2f}")

# ---------- ③ 임베딩 유사도 ----------
E = np.array(model.tok_emb.weight)                # (65, 128)
E = E / np.linalg.norm(E, axis=1, keepdims=True)  # 단위 벡터로 → 내적 = 코사인 (§1 공식)
S = E @ E.T
chars = [itos[i] for i in range(len(itos))]
print("\n임베딩 코사인 유사도: 각 글자와 가장 비슷한 글자 3개")
for probe in ["a", "e", "A", "T", ".", ",", " ", "\n"]:
    i = stoi[probe]
    nn_ = np.argsort(-S[i])[1:4]
    name = lambda c: "⏎" if c == "\n" else ("␠" if c == " " else c)
    print(f"  {name(probe)} → " + ", ".join(f"{name(chars[j])}({S[i,j]:.2f})" for j in nn_))

vowels = [stoi[c] for c in "aeiou"]; cons = [stoi[c] for c in "bcdfghjklmnpqrstvwxz"]
upper = [stoi[c] for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]; lower = [stoi[c] for c in "abcdefghijklmnopqrstuvwxyz"]
def mean_sim(A, B):
    vals = [S[i, j] for i in A for j in B if i != j]
    return float(np.mean(vals))
print(f"\n평균 코사인: 모음↔모음 {mean_sim(vowels, vowels):.2f} | 모음↔자음 {mean_sim(vowels, cons):.2f} | "
      f"대문자↔대문자 {mean_sim(upper, upper):.2f} | 대문자↔소문자 {mean_sim(upper, lower):.2f}")

# 2D로 그려보기 (PCA 2축)
Ec = E - E.mean(0)
U, s, Vt = np.linalg.svd(Ec, full_matrices=False)
P = Ec @ Vt[:2].T
plt.figure(figsize=(8, 7))
for i, c in enumerate(chars):
    col = "tab:red" if c in "aeiou" else ("tab:blue" if c.isupper() else ("tab:green" if c.isalpha() else "gray"))
    plt.scatter(P[i, 0], P[i, 1], c=col, s=20)
    plt.annotate("⏎" if c == "\n" else ("␠" if c == " " else c), (P[i, 0], P[i, 1]), fontsize=9)
plt.title("글자 임베딩 PCA 2D (빨강=모음, 초록=자음, 파랑=대문자, 회색=기호)")
plt.tight_layout(); plt.savefig("fig_embedding.png", dpi=130)
print("\n그림 저장: fig_loss.png, fig_attention.png, fig_embedding.png")
