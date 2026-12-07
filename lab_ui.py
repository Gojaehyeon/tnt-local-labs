"""
tnt-local-labs UI — 실험을 손으로 만져보는 로컬 웹앱 (Gradio + MLX)

  source .venv/bin/activate && python lab_ui.py      →  http://127.0.0.1:7860

탭 1  Grokking 학습 보기  : 숫자를 바꿔 실제로 학습시키고 곡선을 실시간으로 본다
탭 2  Grokking 모델 열기  : a+b 를 넣어 보고, 어텐션과 임베딩 푸리에 스펙트럼을 본다
탭 3  Tiny GPT 생성       : 001 모델에 프롬프트·온도를 넣어 글자를 만들어 본다
"""
import sys, math, time, json, importlib.util
from pathlib import Path
import numpy as np
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["DejaVu Sans", "AppleGothic"]; plt.rcParams["axes.unicode_minus"] = False
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

ROOT = Path(__file__).parent
STATE = {"grok": None, "gpt": None}      # 탭 사이에서 공유하는 학습된 모델

# ──────────────────────────────────────────────────────────── Grokking 모델
class GrokModel(nn.Module):
    """002/train.py 의 1층 Transformer 와 동일. p, d 를 UI에서 바꿀 수 있게 인자로 뺐다."""
    def __init__(self, p, d=128, heads=4, d_mlp=512):
        super().__init__()
        self.p, self.d, self.heads = p, d, heads
        self.tok = nn.Embedding(p + 1, d); self.pos = nn.Embedding(3, d)
        self.qkv = nn.Linear(d, 3 * d, bias=False); self.o = nn.Linear(d, d, bias=False)
        self.up = nn.Linear(d, d_mlp); self.down = nn.Linear(d_mlp, d)
        self.unembed = nn.Linear(d, p, bias=False)

    def forward(self, x, return_attn=False):
        B, T = x.shape; d, H = self.d, self.heads
        h = self.tok(x) + self.pos(mx.arange(T))
        q, k, v = mx.split(self.qkv(h), 3, axis=-1)
        sp = lambda t: t.reshape(B, T, H, d // H).transpose(0, 2, 1, 3)
        q, k, v = sp(q), sp(k), sp(v)
        s = (q @ k.transpose(0, 1, 3, 2)) / math.sqrt(d // H) + mx.triu(mx.full((T, T), -mx.inf), k=1)
        a = mx.softmax(s, axis=-1)
        h = h + self.o((a @ v).transpose(0, 2, 1, 3).reshape(B, T, d))
        h = h + self.down(nn.relu(self.up(h)))
        logits = self.unembed(h[:, -1, :])
        return (logits, a) if return_attn else logits

    def __call__(self, x):
        return self.forward(x)


def grok_data(p, frac, seed):
    a = mx.repeat(mx.arange(p), p); b = mx.tile(mx.arange(p), p)
    x = mx.stack([a, b, mx.full((p * p,), p)], axis=1).astype(mx.int32)
    y = ((a + b) % p).astype(mx.int32)
    perm = mx.random.permutation(p * p, key=mx.random.key(int(seed)))
    n = int(p * p * frac)
    return (x[perm[:n]], y[perm[:n]]), (x[perm[n:]], y[perm[n:]])


def curve_fig(log, p, frac, wd):
    s = [r["step"] for r in log]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(s, [r["tr_acc"] * 100 for r in log], label="train"); ax[0].plot(s, [r["te_acc"] * 100 for r in log], label="test")
    ax[0].set_ylim(0, 102); ax[0].set_xscale("symlog", linthresh=100); ax[0].set_ylabel("accuracy %"); ax[0].set_xlabel("step"); ax[0].legend()
    ax[0].set_title(f"(a+b) mod {p} · 학습 {frac:.0%} · wd {wd:g}")
    ax[1].plot(s, [r["tr_loss"] for r in log], label="train"); ax[1].plot(s, [r["te_loss"] for r in log], label="test")
    ax[1].set_yscale("log"); ax[1].set_xscale("symlog", linthresh=100); ax[1].set_ylabel("cross-entropy"); ax[1].set_xlabel("step"); ax[1].legend()
    ax[1].set_title("손실")
    plt.tight_layout(); return fig


def train_grok(p, frac, wd, lr, steps, seed, every=200):
    """제너레이터: every 스텝마다 (상태 텍스트, 그림) 을 내보내 UI가 실시간으로 갱신된다."""
    p, steps, seed = int(p), int(steps), int(seed)
    mx.random.seed(seed)
    (xtr, ytr), (xte, yte) = grok_data(p, frac, seed)
    model = GrokModel(p); mx.eval(model.parameters())
    opt = optim.AdamW(learning_rate=lr, betas=[0.9, 0.98], weight_decay=wd)
    lf = lambda m, x, y: nn.losses.cross_entropy(m(x), y, reduction="mean")
    step_fn = nn.value_and_grad(model, lf)
    acc = lambda x, y: (model(x).argmax(-1) == y).mean().item()
    log, memo, grok, t0 = [], None, None, time.time()
    for step in range(steps + 1):
        loss, grads = step_fn(model, xtr, ytr); opt.update(model, grads); mx.eval(model.parameters(), opt.state)
        if step % every == 0 or step == steps:
            tr, te = acc(xtr, ytr), acc(xte, yte)
            log.append(dict(step=step, tr_loss=loss.item(), te_loss=lf(model, xte, yte).item(), tr_acc=tr, te_acc=te))
            if memo is None and tr >= 0.99: memo = step
            if grok is None and te >= 0.95: grok = step
            msg = (f"step {step:,}/{steps:,} · {time.time()-t0:.0f}s\n"
                   f"train {tr*100:5.1f}%   test {te*100:5.1f}%\n"
                   f"암기 완료: {memo if memo is not None else '아직'}   일반화: {grok if grok is not None else '아직'}")
            STATE["grok"] = dict(model=model, p=p, log=log)
            fig = curve_fig(log, p, frac, wd); yield msg, fig; plt.close(fig)


# ──────────────────────────────────────────────────────────── Grokking 모델 열기
def load_grok_ckpt():
    ck = ROOT / "experiments/002-grokking/tnt-grok-mod97-wd1.safetensors"
    if not ck.exists():
        return "체크포인트가 없습니다. 002 폴더에서 train.py 30000 1.0 을 먼저 돌리세요."
    m = GrokModel(97); m.load_weights(str(ck)); mx.eval(m.parameters())
    STATE["grok"] = dict(model=m, p=97, log=[])
    return "불러옴: tnt-grok-mod97-wd1 (일반화된 모델, 검증 100%)"


def probe(a, b):
    st = STATE["grok"]
    if st is None:
        return "먼저 탭1에서 학습하거나 '저장된 모델 불러오기'를 누르세요.", None, None
    m, p = st["model"], st["p"]; a, b = int(a) % p, int(b) % p
    x = mx.array([[a, b, p]], dtype=mx.int32)
    logits, attn = m.forward(x, return_attn=True)
    probs = np.array(mx.softmax(logits, axis=-1)[0]); pred = int(probs.argmax()); truth = (a + b) % p
    top = np.argsort(-probs)[:5]
    txt = (f"{a} + {b} mod {p} = {truth}\n모델 답: {pred}  {'✅' if pred == truth else '❌'}\n"
           + "상위 5개: " + ", ".join(f"{int(i)} ({probs[i]*100:.1f}%)" for i in top))
    # 어텐션: '=' 자리(행 2)가 a(열 0)·b(열 1)·=(열 2) 를 얼마나 봤나, 헤드별
    A = np.array(attn[0])[:, 2, :]                       # (heads, 3)
    f1, ax = plt.subplots(figsize=(5, 2.6))
    im = ax.imshow(A, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels([f"a={a}", f"b={b}", "="]); ax.set_yticks(range(A.shape[0])); ax.set_yticklabels([f"head {i}" for i in range(A.shape[0])])
    for i in range(A.shape[0]):
        for j in range(3): ax.text(j, i, f"{A[i,j]:.2f}", ha="center", va="center", fontsize=9, color="black" if A[i,j] < 0.6 else "white")
    ax.set_title("'=' 자리가 참조한 비율"); plt.tight_layout()
    # 임베딩 푸리에 스펙트럼: 숫자 0..p-1 의 임베딩을 숫자 축으로 FFT. 몇 개 주파수만 쓰면 '회로'가 생긴 것
    E = np.array(m.tok.weight)[:p]                       # (p, d)
    F = np.abs(np.fft.rfft(E - E.mean(0), axis=0))       # (p//2+1, d)
    spec = np.linalg.norm(F, axis=1)
    f2, ax2 = plt.subplots(figsize=(6, 2.6))
    ax2.bar(np.arange(len(spec)), spec, color="tab:purple"); ax2.set_xlabel("주파수 k (cos·sin 2πk·x/p)"); ax2.set_ylabel("크기")
    topk = np.argsort(-spec[1:])[:5] + 1
    ax2.set_title("임베딩 푸리에 스펙트럼 · 주요 주파수 " + ", ".join(str(int(k)) for k in topk)); plt.tight_layout()
    return txt, f1, f2


# ──────────────────────────────────────────────────────────── Tiny GPT
def load_gpt():
    d = ROOT / "experiments/001-tinygpt"
    if not (d / "ckpt.safetensors").exists():
        return "001 체크포인트가 없습니다. 001 폴더에서 train.py 2000 을 돌리세요."
    spec = importlib.util.spec_from_file_location("tgpt_model", d / "model.py"); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    run = json.load(open(d / "run.json")); itos = {int(k): v for k, v in run["vocab"].items()}
    m = mod.GPT(len(itos), **run["cfg"]); m.load_weights(str(d / "ckpt.safetensors")); mx.eval(m.parameters())
    STATE["gpt"] = dict(model=m, itos=itos, stoi={v: k for k, v in itos.items()}, cfg=run["cfg"])
    return f"불러옴: tiny GPT {run['cfg']} · 어휘 {len(itos)}"


def generate(prompt, n, temp, seed):
    st = STATE["gpt"]
    if st is None:
        msg = load_gpt(); st = STATE["gpt"]
        if st is None: return msg
    stoi = st["stoi"]; prompt = "".join(c for c in prompt if c in stoi) or "\n"
    idx = mx.array([[stoi[c] for c in prompt]])
    out = st["model"].generate(idx, int(n), temperature=float(temp), key=mx.random.key(int(seed)))
    return "".join(st["itos"][int(i)] for i in out[0])



# ──────────────────────────────────────────────────────────── Tiny GPT 만들기 (실시간 학습)
def _gpt_module():
    d = ROOT / "experiments/001-tinygpt"
    spec = importlib.util.spec_from_file_location("tgpt_model", d / "model.py"); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    spec2 = importlib.util.spec_from_file_location("tgpt_data", d / "data.py"); dat = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(dat)
    return mod, dat


def train_gpt(text_choice, n_layer, d_model, n_head, ctx, steps, lr, seed, every=100):
    """제너레이터: every 스텝마다 (상태, 손실 곡선, 지금 모델이 뱉는 글) 을 내보낸다."""
    mod, dat = _gpt_module()
    path = {"셰익스피어 (영어, 1.1MB)": ROOT / "experiments/001-tinygpt/data/shakespeare.txt"}[text_choice]
    tok, train, val = dat.load(str(path))
    n_layer, d_model, n_head, ctx, steps, seed = int(n_layer), int(d_model), int(n_head), int(ctx), int(steps), int(seed)
    if d_model % n_head: 
        yield f"d_model({d_model})은 n_head({n_head})로 나누어떨어져야 합니다.", None, ""; return
    model = mod.GPT(tok.vocab_size, ctx=ctx, d_model=d_model, n_layer=n_layer, n_head=n_head); mx.eval(model.parameters())
    n_params = mod.n_params(model)
    opt = optim.AdamW(learning_rate=lr, weight_decay=0.01)
    lf = lambda m, x, y: nn.losses.cross_entropy(m(x), y, reduction="mean")
    step_fn = nn.value_and_grad(model, lf)
    key = mx.random.key(seed); log = []; t0 = time.time()
    prompt = mx.array([tok.encode("\n")])
    for step in range(steps + 1):
        key, sub = mx.random.split(key)
        x, y = dat.get_batch(train, 64, ctx, sub)
        loss, grads = step_fn(model, x, y); opt.update(model, grads); mx.eval(model.parameters(), opt.state)
        if step % every == 0 or step == steps:
            key, s1, s2 = mx.random.split(key, 3)
            vx, vy = dat.get_batch(val, 64, ctx, s1); vl = lf(model, vx, vy).item()
            log.append(dict(step=step, train=loss.item(), val=vl))
            sample = tok.decode(model.generate(prompt, 200, key=s2)[0])
            STATE["gpt"] = dict(model=model, itos=tok.itos, stoi=tok.stoi, cfg=dict(ctx=ctx, d_model=d_model, n_layer=n_layer, n_head=n_head))
            fig, ax = plt.subplots(figsize=(7, 3.6))
            ax.plot([r["step"] for r in log], [r["train"] for r in log], label="train"); ax.plot([r["step"] for r in log], [r["val"] for r in log], label="val")
            ax.axhline(math.log(tok.vocab_size), ls="--", c="gray", label=f"random ln({tok.vocab_size})={math.log(tok.vocab_size):.2f}")
            ax.set_xlabel("step"); ax.set_ylabel("loss"); ax.legend(); ax.set_title(f"{n_layer}층 · d{d_model} · {n_head}헤드 · ctx{ctx} · {n_params:,} 파라미터"); plt.tight_layout()
            msg = (f"step {step:,}/{steps:,} · {time.time()-t0:.0f}s · 파라미터 {n_params:,}개\n"
                   f"train {loss.item():.3f}   val {vl:.3f}   (무작위 {math.log(tok.vocab_size):.2f})\n"
                   f"정답 글자에 주는 평균 확률 ≈ {math.exp(-vl)*100:.0f}%  → 후보 65개를 {math.exp(vl):.1f}개로 좁힘")
            yield msg, fig, sample; plt.close(fig)

# ──────────────────────────────────────────────────────────── UI
with gr.Blocks(title="tnt-local-labs") as demo:
    gr.Markdown("# tnt-local-labs · 실험 만져보기\nLocal. Efficient. Open. Personal.")
    with gr.Tab("1 · Grokking 학습 보기"):
        gr.Markdown("숫자를 바꾸고 **학습 시작**. 학습(train)은 금방 100%가 되고, 검증(test)은 한참 뒤에 갑자기 오른다. weight decay를 0으로 두면 어떻게 되는지, 학습 비율을 50%로 올리면 얼마나 빨라지는지 직접 보세요.")
        with gr.Row():
            p_in = gr.Dropdown([97, 113, 59], value=97, label="p (소수)")
            frac_in = gr.Slider(0.2, 0.8, value=0.3, step=0.05, label="학습 비율")
            wd_in = gr.Slider(0, 3, value=1.0, step=0.1, label="weight decay")
            lr_in = gr.Dropdown([1e-3, 3e-4, 3e-3], value=1e-3, label="학습률")
            steps_in = gr.Slider(1000, 40000, value=30000, step=1000, label="스텝")
            seed_in = gr.Number(0, label="seed", precision=0)
        run_btn = gr.Button("학습 시작", variant="primary")
        status = gr.Textbox(label="상태", lines=3)
        curve = gr.Plot(label="곡선")
        run_btn.click(train_grok, [p_in, frac_in, wd_in, lr_in, steps_in, seed_in], [status, curve])
    with gr.Tab("2 · Grokking 모델 열기"):
        gr.Markdown("탭1에서 방금 학습한 모델, 또는 저장된 일반화 모델에 문제를 내 본다. 어텐션이 a·b 를 어떻게 보는지, 임베딩이 몇 개 주파수로 덧셈을 푸는지 보인다.")
        with gr.Row():
            load_btn = gr.Button("저장된 모델 불러오기 (tnt-grok-mod97-wd1)")
            load_msg = gr.Textbox(label="", lines=1)
        load_btn.click(load_grok_ckpt, [], [load_msg])
        with gr.Row():
            a_in = gr.Slider(0, 96, value=40, step=1, label="a"); b_in = gr.Slider(0, 96, value=75, step=1, label="b")
        ask = gr.Button("물어보기", variant="primary")
        ans = gr.Textbox(label="답", lines=3)
        with gr.Row():
            attn_plot = gr.Plot(label="어텐션"); fft_plot = gr.Plot(label="푸리에")
        ask.click(probe, [a_in, b_in], [ans, attn_plot, fft_plot])
        a_in.release(probe, [a_in, b_in], [ans, attn_plot, fft_plot]); b_in.release(probe, [a_in, b_in], [ans, attn_plot, fft_plot])
    with gr.Tab("3 · Tiny GPT 만들기"):
        gr.Markdown("**처음부터 학습시킨다.** 구조를 고르고 학습을 누르면 손실 곡선과 함께 **지금 이 순간 모델이 쓰는 글**이 100스텝마다 바뀐다. 무작위 글자 → 가짜 단어 → 대본 형식 → 문장. 층을 1로, 차원을 32로 줄여 얼마나 멍청해지는지, 2000스텝 뒤에도 더 돌리면 val이 멈추는지 보세요.")
        with gr.Row():
            text_in = gr.Dropdown(["셰익스피어 (영어, 1.1MB)"], value="셰익스피어 (영어, 1.1MB)", label="텍스트")
            layer_in = gr.Slider(1, 8, value=4, step=1, label="층 (n_layer)")
            dm_in = gr.Dropdown([32, 64, 128, 256], value=128, label="차원 (d_model)")
            head_in = gr.Dropdown([1, 2, 4, 8], value=4, label="헤드 (n_head)")
            ctx_in = gr.Dropdown([32, 64, 128, 256], value=256, label="컨텍스트 (ctx)")
        with gr.Row():
            gsteps = gr.Slider(200, 10000, value=2000, step=100, label="스텝"); glr = gr.Dropdown([1e-3, 3e-4, 3e-3], value=1e-3, label="학습률"); gseed2 = gr.Number(42, label="seed", precision=0)
        gtrain = gr.Button("학습 시작", variant="primary")
        gstatus = gr.Textbox(label="상태", lines=3)
        with gr.Row():
            gcurve = gr.Plot(label="손실"); gsample = gr.Textbox(label="지금 모델이 쓰는 글 (200자)", lines=12)
        gtrain.click(train_gpt, [text_in, layer_in, dm_in, head_in, ctx_in, gsteps, glr, gseed2], [gstatus, gcurve, gsample])
    with gr.Tab("4 · Tiny GPT 생성"):
        gr.Markdown("탭3에서 방금 학습한 모델(없으면 001 저장본)로 생성. 온도를 0.3으로 내리면 반복되고, 1.5로 올리면 글자가 깨진다.")
        with gr.Row():
            prompt_in = gr.Textbox("ROMEO:\n", label="프롬프트", lines=2)
            n_in = gr.Slider(50, 600, value=300, step=50, label="글자 수"); temp_in = gr.Slider(0.2, 1.8, value=1.0, step=0.1, label="온도"); gseed = gr.Number(0, label="seed", precision=0)
        gen_btn = gr.Button("생성", variant="primary"); gen_out = gr.Textbox(label="생성 결과", lines=14)
        gen_btn.click(generate, [prompt_in, n_in, temp_in, gseed], [gen_out])

if __name__ == "__main__":
    demo.queue().launch(server_name="127.0.0.1", server_port=7860, inbrowser=False)
