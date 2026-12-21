# -*- coding: utf-8 -*-
"""
GAU 的长度泛化：为什么把 n 固定成预训练长度反而更好
参考：苏剑林《听说Attention与Softmax更配哦～》
      https://spaces.ac.cn/archives/9019

GAU 的注意力用 (1/n)·relu²(q·k/√s) 归一化，归一化因子随 n 衰减；
Softmax 的归一化因子 Z = Σexp(q·k/√d) 因为注意力是局部的，量级接近常数。
脚本在"局部聚焦 + 远程衰减"的合成 logits 上比较两者随 n 的变化。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.ticker import FuncFormatter, NullFormatter

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['mathtext.fontset'] = 'cm'
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(0)
D = 64
N_MAX = 2048
DECAY = 16.0                      # RoPE 式远程衰减长度
lengths = np.array([64, 128, 256, 512, 1024, 2048])

noise = 0.5 * rng.standard_normal(N_MAX)      # 固定噪声，保证不同 n 是嵌套的
V = rng.standard_normal((N_MAX, D)) / np.sqrt(D)


def softmax_weights(s):
    e = np.exp(s - s.max())
    return e / e.sum()


def relu2_weights(s):
    r = np.maximum(s, 0.0) ** 2
    return r / r.sum()


def score(n):
    return -np.arange(n) / DECAY + noise[:n]


Z_sof, Z_gau, H_sof, OUT_gau, OUT_relu2, OUT_sof = [], [], [], [], [], []
for n in lengths:
    s = score(n)
    p = softmax_weights(s)
    w = relu2_weights(s)
    Z_sof.append(np.exp(s).sum())
    Z_gau.append((np.maximum(s, 0.0) ** 2).sum() / n)     # GAU 的实际归一化因子
    H_sof.append(-(p * np.log(p)).sum())
    OUT_sof.append(np.linalg.norm(p @ V[:n]))
    OUT_gau.append(np.linalg.norm((w / n) @ V[:n]))       # 1/n·relu²，不重新归一化
    OUT_relu2.append(np.linalg.norm(w @ V[:n]))           # 自己学归一化因子的版本

Z_sof, Z_gau = np.array(Z_sof), np.array(Z_gau)
OUT_gau, OUT_relu2, OUT_sof = np.array(OUT_gau), np.array(OUT_relu2), np.array(OUT_sof)
ref = np.searchsorted(lengths, 512)

print("=== 归一化因子随长度的变化（n = 64 → 2048）===")
print("Softmax 的 Z：            %.3f → %.3f，比值 %.3f"
      % (Z_sof[0], Z_sof[-1], Z_sof[-1] / Z_sof[0]))
print("GAU 的 (1/n)Σrelu²：      %.4f → %.4f，比值 %.3f"
      % (Z_gau[0], Z_gau[-1], Z_gau[-1] / Z_gau[0]))
print("Softmax 注意力熵：        %.3f → %.3f（log n 增长了 %.2f）"
      % (H_sof[0], H_sof[-1], np.log(lengths[-1] / lengths[0])))
print("输出范数（相对 n=512）：GAU 在 n=64 时 %.3f，n=2048 时 %.3f"
      % (OUT_gau[0] / OUT_gau[ref], OUT_gau[-1] / OUT_gau[ref]))
print("输出范数（相对 n=512）：Softmax 在 n=64 时 %.3f，n=2048 时 %.3f"
      % (OUT_sof[0] / OUT_sof[ref], OUT_sof[-1] / OUT_sof[ref]))

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))

axes[0].loglog(lengths, Z_sof, "o-", label="Softmax: Σexp(q·k/√d)")
axes[0].loglog(lengths, Z_gau, "s-", label="GAU: (1/n)Σrelu^2(q·k/√s)")
axes[0].loglog(lengths, Z_sof[0] * lengths / lengths[0], "k:", label="参考斜率 O(n)")
axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, p: "%g" % v))
axes[0].yaxis.set_minor_formatter(NullFormatter())
axes[0].set_xlabel("序列长度 n")
axes[0].set_ylabel("归一化因子")
axes[0].set_title("Softmax 的归一化因子与 n 无关，GAU 的按 1/n 衰减")
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3, which="both")

axes[1].semilogx(lengths, OUT_gau / OUT_gau[ref], "s-", label="GAU: (1/n)relu^2（n 随长度变）")
axes[1].semilogx(lengths, OUT_relu2 / OUT_relu2[ref], "^-", label="relu^2 + 学到的 Z（方案三）")
axes[1].semilogx(lengths, OUT_sof / OUT_sof[ref], "o-", label="Softmax")
axes[1].axhline(1.0, color="gray", ls=":")
axes[1].set_xlabel("序列长度 n")
axes[1].set_ylabel("输出范数 / n=512 时的输出范数")
axes[1].set_title("长度偏离预训练长度时，GAU 的输出尺度漂移")
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3, which="both")

plt.tight_layout()
plt.savefig("fig_07_05_gau_length_norm.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_05_gau_length_norm.png")
