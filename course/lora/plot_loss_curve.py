"""从全量训练的 trainer_state.json 画损失曲线（交付物）。

用法：python course/lora/plot_loss_curve.py
输出：course/lora/results/loss_curve_full.png
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# Windows 中文字体，找不到就退回英文标签
FONT_CANDIDATES = ["Microsoft YaHei", "SimHei", "SimSun", "DengXian"]
available = {f.name for f in font_manager.fontManager.ttflist}
cn_font = next((f for f in FONT_CANDIDATES if f in available), None)
if cn_font:
    plt.rcParams["font.sans-serif"] = [cn_font]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1].parent
STATE = ROOT.parent / "RAGAssets/runtime/saves/ragmentor-qlora-full/trainer_state.json"
OUT = Path(__file__).resolve().parent / "results/loss_curve_full.png"
OUT.parent.mkdir(parents=True, exist_ok=True)

state = json.loads(STATE.read_text(encoding="utf-8"))
records = [r for r in state["log_history"] if "loss" in r]
steps = [r["step"] for r in records]
losses = [r["loss"] for r in records]

fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
ax.plot(steps, losses, color="#c0392b", linewidth=1.4, label="train loss")

# 5 步滑动平均，让下降趋势更清晰
window = 5
if len(losses) >= window:
    smooth = [
        sum(losses[max(0, i - window + 1):i + 1]) / len(losses[max(0, i - window + 1):i + 1])
        for i in range(len(losses))
    ]
    ax.plot(steps, smooth, color="#2c3e50", linewidth=2.0, label=f"{window}-step moving avg")

ax.set_xlabel("Training step")
ax.set_ylabel("Loss")
ax.set_title("RAGMentor P4 - QLoRA fine-tuning loss (Qwen2.5-3B, 9086 samples, 1 epoch)")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(OUT, bbox_inches="tight")
print(f"saved: {OUT}")
print(f"points={len(records)} first={losses[0]:.4f} last={losses[-1]:.4f} mean_train_loss={sum(losses)/len(losses):.4f}")
