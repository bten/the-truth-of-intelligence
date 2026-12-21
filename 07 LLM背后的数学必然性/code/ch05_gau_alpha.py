# -*- coding: utf-8 -*-
"""
GAU-α：为什么"两层 GAU"可以整体替换掉 Attention + FFN
参考：苏剑林《GAU-α：尝鲜体验快好省的下一代Attention》
      https://spaces.ac.cn/archives/9052

GAU-α = RoFormerV2 骨架 + 两层 GAU + 熵不变性 Softmax + 无 Warmup。
脚本核算参数量与计算量：d 为 hidden，GAU 的扩张比固定为 e = 2d 时，
两层 GAU 与"一次 Attention + 一次 FFN"在参数量上恰好相等，而注意力部分
只有一个头（head_size s = 128），省掉了 h 倍的 n×n 矩阵。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['mathtext.fontset'] = 'cm'
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

d = 768          # hidden_size（BERT-base 量级）
h = 12           # 头数
s = 128          # GAU 的 head_size
e = 2 * d        # GAU 的扩张比

# ---------- 参数量 ----------
p_attn = 4 * d ** 2                      # Wq, Wk, Wv, Wo
p_ffn = 8 * d ** 2                       # e = 4d 的两层 MLP
p_gau = 3 * d * e + d * s                # Wu, Wv, Wo 加 Wz
print("=== 单块参数量（d = %d）===" % d)
print("  Attention：4d²      = %.3f M" % (p_attn / 1e6))
print("  FFN（e=4d）：8d²    = %.3f M" % (p_ffn / 1e6))
print("  GAU（e=2d）：3de+ds = %.3f M" % (p_gau / 1e6))
print("  两层 GAU：            = %.3f M" % (2 * p_gau / 1e6))
print("  Attention+FFN：12d²  = %.3f M，与两层 GAU 相差 %.2f%%"
      % ((p_attn + p_ffn) / 1e6, 100 * abs(2 * p_gau - (p_attn + p_ffn)) / (p_attn + p_ffn)))

# ---------- 计算量 ----------
def flops_standard(n):
    return 12 * n * d ** 2 + 2 * n ** 2 * d


def flops_two_gau(n):
    return 2 * (3 * n * d * e) + 2 * n ** 2 * s


print("\n=== 计算量（乘加次数）===")
for n in (512, 2048, 4096):
    fs, fg = flops_standard(n), flops_two_gau(n)
    print("  n=%5d：标准 %.3e，两层 GAU %.3e，比值 %.3f" % (n, fs, fg, fg / fs))

print("\n=== 注意力 score 矩阵的显存 ===")
print("  标准多头：h·n² = %d·n²；GAU 单头：1·n²，节省 %d 倍" % (h, h))
print("  同时 GAU 的二次项系数从 2d=%d 降到 2s=%d，再省 %.1f 倍"
      % (2 * d, 2 * s, d / s))

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))

labels = ["Attention\n4d^2", "FFN\n8d^2", "GAU\n3de", "两层 GAU", "Attn+FFN"]
values = [p_attn, p_ffn, p_gau, 2 * p_gau, p_attn + p_ffn]
colors = ["#66c", "#c96", "#5a5", "#2a2", "#999"]
axes[0].bar(labels, np.array(values) / 1e6, color=colors)
axes[0].set_ylabel("参数量 (M)")
axes[0].set_title("e = 2d 时，两层 GAU ≈ Attention + FFN")
axes[0].grid(alpha=0.3, axis="y")
axes[0].text(3, 2 * p_gau / 1e6 + 0.1, "%.2f M" % (2 * p_gau / 1e6), ha="center", fontsize=9)
axes[0].text(4, (p_attn + p_ffn) / 1e6 + 0.1, "%.2f M" % ((p_attn + p_ffn) / 1e6),
             ha="center", fontsize=9)

ns = np.logspace(np.log10(128), np.log10(8192), 200)
axes[1].loglog(ns, flops_standard(ns), label="Attention + FFN")
axes[1].loglog(ns, flops_two_gau(ns), label="两层 GAU（单头 s=128）")
axes[1].axvline(512, color="gray", ls=":")
axes[1].set_xlabel("序列长度 n")
axes[1].set_ylabel("单块乘加次数")
axes[1].set_title("长序列下 GAU 的二次项更便宜")
axes[1].grid(alpha=0.3, which="both")
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.savefig("fig_07_05_gau_alpha.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_05_gau_alpha.png")
