"""
002 · Grokking 재현  (Power et al. 2022, Nanda et al. 2023 설정)

과제: a, b ∈ [0, 97) 에 대해 (a + b) mod 97 을 맞힌다.
      입력 토큰열 [a, b, '='] 를 넣고 '=' 자리에서 답을 예측한다.
      가능한 쌍 97×97 = 9,409개 중 30%만 학습, 나머지 70%로 검증.

기대 현상:
  1) 학습 정확도는 금방 100% (암기)
  2) 검증 정확도는 한참 동안 ~1% (무작위)
  3) 어느 순간 검증 정확도가 갑자기 100% 근처로 뜀 (일반화 = grokking)
  weight decay 가 없으면 3) 이 안 오거나 매우 늦게 온다.

모델: 1층 Transformer (LayerNorm 없음, Nanda 설정). d_model 128, 4 head, FFN 512.
"""
import json, math, sys, time
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

P = 97                      # 소수. 일지 §11.B
TRAIN_FRAC = 0.3
D, HEADS, D_MLP = 128, 4, 512
LR, WD = 1e-3, float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 30000
EVAL_EVERY = 100
SEED = 0
EQ = P                      # '=' 토큰 id. 어휘 = 0..96 숫자 + '='  → 98개


class OneLayerTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(P + 1, D)
        self.pos = nn.Embedding(3, D)
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.o = nn.Linear(D, D, bias=False)
        self.up = nn.Linear(D, D_MLP)
        self.down = nn.Linear(D_MLP, D)
        self.unembed = nn.Linear(D, P, bias=False)      # 답은 0..96 중 하나

    def __call__(self, x):                               # x: (B, 3)
        B, T = x.shape
        h = self.tok(x) + self.pos(mx.arange(T))
        q, k, v = mx.split(self.qkv(h), 3, axis=-1)
        sp = lambda t: t.reshape(B, T, HEADS, D // HEADS).transpose(0, 2, 1, 3)
        q, k, v = sp(q), sp(k), sp(v)
        s = (q @ k.transpose(0, 1, 3, 2)) / math.sqrt(D // HEADS)
        s = s + mx.triu(mx.full((T, T), -mx.inf), k=1)  # causal
        a = mx.softmax(s, axis=-1) @ v
        h = h + self.o(a.transpose(0, 2, 1, 3).reshape(B, T, D))
        h = h + self.down(nn.relu(self.up(h)))
        return self.unembed(h[:, -1, :])                 # '=' 자리의 로짓만 (B, P)


def make_data(seed):
    a = mx.repeat(mx.arange(P), P)
    b = mx.tile(mx.arange(P), P)
    x = mx.stack([a, b, mx.full((P * P,), EQ)], axis=1).astype(mx.int32)
    y = ((a + b) % P).astype(mx.int32)
    perm = mx.random.permutation(P * P, key=mx.random.key(seed))
    n = int(P * P * TRAIN_FRAC)
    tr, te = perm[:n], perm[n:]
    return (x[tr], y[tr]), (x[te], y[te])


def loss_fn(model, x, y):
    return nn.losses.cross_entropy(model(x), y, reduction="mean")


def accuracy(model, x, y):
    return (model(x).argmax(-1) == y).mean().item()


def main():
    (xtr, ytr), (xte, yte) = make_data(SEED)
    model = OneLayerTransformer()
    mx.eval(model.parameters())
    from mlx.utils import tree_flatten
    n_params = sum(v.size for _, v in tree_flatten(model.parameters()))
    print(f"p={P}  학습 {len(ytr):,}쌍 / 검증 {len(yte):,}쌍  | 파라미터 {n_params:,}  | wd={WD}  steps={STEPS}")

    opt = optim.AdamW(learning_rate=LR, betas=[0.9, 0.98], weight_decay=WD)
    step_fn = nn.value_and_grad(model, loss_fn)
    log, grok_step, t0 = [], None, time.time()

    for step in range(STEPS + 1):
        loss, grads = step_fn(model, xtr, ytr)          # 전체 배치
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state)
        if step % EVAL_EVERY == 0:
            tr_acc, te_acc = accuracy(model, xtr, ytr), accuracy(model, xte, yte)
            te_loss = loss_fn(model, xte, yte).item()
            log.append(dict(step=step, train_loss=loss.item(), test_loss=te_loss, train_acc=tr_acc, test_acc=te_acc))
            if grok_step is None and te_acc >= 0.95:
                grok_step = step
            if step % 1000 == 0 or (grok_step == step):
                flag = "  ◀ grokking!" if grok_step == step else ""
                print(f"step {step:6d} | train loss {loss.item():.4f} acc {tr_acc*100:5.1f}% | test loss {te_loss:.4f} acc {te_acc*100:5.1f}% | {time.time()-t0:4.0f}s{flag}")

    first_memo = next((r["step"] for r in log if r["train_acc"] >= 0.99), None)
    print(f"\n암기 완료(train≥99%): step {first_memo}   일반화(test≥95%): step {grok_step}")
    tag = f"wd{WD:g}"
    json.dump(dict(p=P, train_frac=TRAIN_FRAC, wd=WD, lr=LR, seed=SEED, n_params=n_params,
                   memorize_step=first_memo, grok_step=grok_step, log=log), open(f"run_{tag}.json", "w"))
    model.save_weights(f"tnt-grok-mod{P}-{tag}.safetensors")
    print(f"저장: run_{tag}.json, tnt-grok-mod{P}-{tag}.safetensors  ({time.time()-t0:.0f}초)")


if __name__ == "__main__":
    main()
