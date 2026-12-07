"""run_wd*.json 들을 읽어 정확도·손실 곡선을 한 그림에. 학습(암기)과 검증(일반화) 시점의 간격이 grokking."""
import glob, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["DejaVu Sans", "AppleGothic"]; plt.rcParams["axes.unicode_minus"] = False; plt.rcParams["mathtext.fontset"] = "dejavusans"

runs = {f: json.load(open(f)) for f in sorted(glob.glob("run_wd*.json"))}
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for f, r in runs.items():
    wd = r["wd"]; L = r["log"]; s = [x["step"] for x in L]
    ls = "-" if wd > 0 else "--"
    axes[0].plot(s, [x["train_acc"] * 100 for x in L], ls, label=f"train (wd={wd:g})")
    axes[0].plot(s, [x["test_acc"] * 100 for x in L], ls, label=f"test (wd={wd:g})")
    axes[1].plot(s, [x["train_loss"] for x in L], ls, label=f"train (wd={wd:g})")
    axes[1].plot(s, [x["test_loss"] for x in L], ls, label=f"test (wd={wd:g})")
    if r["grok_step"]:
        axes[0].axvline(r["grok_step"], c="gray", lw=0.8, ls=":")
        axes[0].annotate(f"grok @ {r['grok_step']}", (r["grok_step"], 50), fontsize=8)
axes[0].set_xscale("log"); axes[0].set_ylabel("accuracy (%)"); axes[0].set_xlabel("step (log)"); axes[0].legend(fontsize=8)
axes[0].set_title("(a+b) mod 97 · 학습 30% / 검증 70%")
axes[1].set_xscale("log"); axes[1].set_yscale("log"); axes[1].set_ylabel("cross-entropy"); axes[1].set_xlabel("step (log)"); axes[1].legend(fontsize=8)
axes[1].set_title("손실: 암기 뒤에도 검증 손실은 한참 뒤에 떨어진다")
plt.tight_layout(); plt.savefig("fig_grokking.png", dpi=130)
for f, r in runs.items():
    print(f"wd={r['wd']:g}: 암기 step {r['memorize_step']}, 일반화 step {r['grok_step']}, 최종 test acc {r['log'][-1]['test_acc']*100:.1f}%")
print("저장: fig_grokking.png")
