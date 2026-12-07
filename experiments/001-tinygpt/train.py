"""
3단계: 학습 (Day 001 §2 손실 함수·경사하강, §3 역전파)

손실 = 교차 엔트로피 = -log(정답 글자에 준 확률) 의 평균.
  - 모델이 정답에 확률 1을 주면 손실 0, 확률 1/65(무작위)면 ln 65 ≈ 4.17.
역전파는 mx.value_and_grad 한 줄. §3에서 손으로 한 (-8)(12)(2) 를 MLX가 전 파라미터에 대해 한다.
갱신은 §2의 w ← w - α·dL/dw. 여기선 AdamW(학습률을 파라미터별로 자동 조절하는 경사하강 변형).
"""
import math, time, json, sys
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from data import load, get_batch
from model import GPT, n_params

# ---- Day 001 §11.A 사양 ----
CFG = dict(ctx=256, d_model=128, n_layer=4, n_head=4)
BATCH = 64
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
LR = 1e-3
EVAL_EVERY = 100


def loss_fn(model, x, y):
    logits = model(x)                                         # (B, T, vocab)
    return nn.losses.cross_entropy(logits, y, reduction="mean")


@mx.compile
def _noop(x):
    return x


def estimate(model, data, key, iters=20):
    """검증 손실: 학습에 안 쓴 텍스트로 측정 (암기와 일반화를 구분하는 유일한 방법)"""
    losses = []
    for _ in range(iters):
        key, sub = mx.random.split(key)
        x, y = get_batch(data, BATCH, CFG["ctx"], sub)
        losses.append(loss_fn(model, x, y).item())
    return sum(losses) / len(losses)


def main():
    tok, train, val = load("data/shakespeare.txt")
    model = GPT(tok.vocab_size, **CFG)
    mx.eval(model.parameters())
    print(f"파라미터 {n_params(model):,}개  | 어휘 {tok.vocab_size}  | 무작위 기준 손실 ln({tok.vocab_size}) = {math.log(tok.vocab_size):.3f}")

    opt = optim.AdamW(learning_rate=LR, weight_decay=0.01)
    loss_and_grad = nn.value_and_grad(model, loss_fn)     # §3 역전파가 이 한 줄
    key = mx.random.key(42)
    log = []

    # 학습 전 생성: 무작위 가중치가 뭘 뱉는지 본다
    prompt = mx.array([tok.encode("\n")])
    print("\n[학습 전 생성]", repr(tok.decode(model.generate(prompt, 100, key=key)[0])[:100]))

    t0 = time.time()
    for step in range(STEPS + 1):
        key, sub = mx.random.split(key)
        x, y = get_batch(train, BATCH, CFG["ctx"], sub)
        loss, grads = loss_and_grad(model, x, y)          # 순전파 + 역전파
        opt.update(model, grads)                          # §2  w ← w - α·∇L  (Adam 변형)
        mx.eval(model.parameters(), opt.state)

        if step % EVAL_EVERY == 0:
            key, sub = mx.random.split(key)
            vl = estimate(model, val, sub)
            log.append({"step": step, "train": loss.item(), "val": vl})
            print(f"step {step:5d} | train {loss.item():.3f} | val {vl:.3f} | {time.time()-t0:5.0f}s")
        if step in (500, 1000):
            key, sub = mx.random.split(key)
            print(f"   [{step}스텝 생성]", repr(tok.decode(model.generate(prompt, 120, key=sub)[0])[:120]))

    print("\n[학습 후 생성 300자]")
    key, sub = mx.random.split(key)
    print(tok.decode(model.generate(prompt, 300, key=sub)[0]))

    # 저장: 가중치와 로그. 4단계(관찰)에서 쓴다
    model.save_weights("ckpt.safetensors")
    json.dump({"cfg": CFG, "log": log, "vocab": tok.itos}, open("run.json", "w"), ensure_ascii=False)
    print(f"\n저장: ckpt.safetensors, run.json  (총 {time.time()-t0:.0f}초)")


if __name__ == "__main__":
    main()
