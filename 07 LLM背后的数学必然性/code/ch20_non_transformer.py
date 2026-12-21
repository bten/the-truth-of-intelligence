# -*- coding: utf-8 -*-
"""
非 Transformer 结构的共同骨架：token-mixing 与 channel-mixing

参考：苏剑林《也来盘点一些最近的非Transformer工作》
      https://spaces.ac.cn/archives/8431

所有这类模型都可以写成两层混合的堆叠：
    X <- X + TokenMixing(X)        # 在序列维（n）上混合
    X <- X + ChannelMixing(X)      # 在特征维（d）上逐位置混合（FFN）
区别只在 TokenMixing 用什么算子：

    自注意力        A = softmax(QK^T/sqrt(d)),  O = A V        O(2 n^2 d)
    MLP-Mixer       A 为 n x n 可训练矩阵（无 softmax）          O(n^2 d)
    FNet            用 DFT 取代 A：A = Re(F_n)                  O(n d log n)
    gMLP            沿序列维的线性 + 门控                        O(n d D_g)

本脚本量化这些算子的 FLOPs、以及"混合矩阵"的谱性质：
  DFT 的复数形式是酉矩阵（奇异值全 1、保 2-范数），而 softmax 注意力是
  行随机矩阵（奇异值 <= 1、一般严格收缩）。FNet 实际取 Re(DFT)，
  因此它既不是行随机矩阵，也不严格保范数——它是一次固定的、
  与数据无关的线性基变换，而不是概率混合。

运行：python ch20_non_transformer.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams["axes.unicode_minus"] = False
try:
    fm.fontManager.addfont("C:/Windows/Fonts/simhei.ttf")
    plt.rcParams["font.sans-serif"] = ["SimHei"]
except Exception:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

rng = np.random.default_rng(4)
out_dir = os.path.dirname(os.path.abspath(__file__))

d = 768
D_t = 256          # Mixer 的 token-mixing 隐层
D_g = 2 * d        # gMLP 的序列门控隐层

def flops(n):
    attn = 2 * n * n * d
    mixer_full = n * n * d
    mixer_lowrank = 2 * n * D_t * d
    fnet = 2 * n * d * np.log2(n)                 # 两个方向的 FFT 里只算序列方向
    gmlp = 0.5 * n * n * d                        # 空间门控：n×n 线性作用在 d/2 个通道上
    return {"自注意力": attn, "MLP-Mixer(n×n)": mixer_full,
            "MLP-Mixer(低秩)": mixer_lowrank, "FNet": fnet, "gMLP": gmlp}

n0 = 512
f0 = flops(n0)
print("=== token-mixing 的计算量（n=%d, d=%d）===" % (n0, d))
for k, v in f0.items():
    print("%-16s %10.3e FLOPs，相对自注意力 %.3fx"
          % (k, v, v / f0["自注意力"]))
print("注意：FNet 比自注意力省 %.1f 倍，但这是以放弃数据相关的混合为代价"
      % (f0["自注意力"] / f0["FNet"]))

# ----------------------------------------------------------------------
# 混合矩阵的谱性质
# ----------------------------------------------------------------------
ns = 64
F = np.fft.fft(np.eye(ns)) / np.sqrt(ns)          # 归一化 DFT
unit_err = np.abs(F.conj().T @ F - np.eye(ns)).max()
sv_F = np.linalg.svd(F, compute_uv=False)
sv_ReF = np.linalg.svd(F.real, compute_uv=False)

# 一个随机 softmax 注意力矩阵
logits = rng.normal(size=(ns, ns)) / np.sqrt(ns)
A = np.exp(logits - logits.max(1, keepdims=True))
A /= A.sum(1, keepdims=True)
sv_A = np.linalg.svd(A, compute_uv=False)

x = rng.normal(size=(ns, 1))
norm_Fc = np.linalg.norm(F @ x) / np.linalg.norm(x)
norm_ReF = np.linalg.norm(F.real @ x) / np.linalg.norm(x)
norm_A = np.linalg.norm(A @ x) / np.linalg.norm(x)

print("\n=== 混合矩阵的谱 ===")
print("DFT 酉性误差 ||F^H F - I||_max = %.2e" % unit_err)
print("DFT 奇异值范围 [%.6f, %.6f]（全为 1）" % (sv_F.min(), sv_F.max()))
print("复数 DFT 的 2-范数保持率 = %.6f（严格保范）" % norm_Fc)
print("FNet 实际用的 Re(DFT)：算子范数 = %.4f，2-范数保持率 = %.4f"
      % (sv_ReF.max(), norm_ReF))
print("softmax 注意力奇异值最大 = %.4f，2-范数收缩率 = %.4f"
      % (sv_A.max(), norm_A))
print("Re(DFT) 行和：第 0 行 %.3f，其余行最大 |sum| %.2e（不是行随机矩阵）"
      % (F.real[0].sum(), np.abs(F.real[1:].sum(1)).max()))

# ----------------------------------------------------------------------
# 绘图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5))

ns_grid = np.array([64, 128, 256, 512, 1024, 2048])
curves = {k: [] for k in f0}
for nn in ns_grid:
    ff = flops(nn)
    for k in curves:
        curves[k].append(ff[k])
for k, style in zip(curves, ["-o", "-s", "-^", "-d", "-v"]):
    axes[0].loglog(ns_grid, curves[k], style, label=k)
axes[0].set_xlabel("序列长度 n")
axes[0].set_ylabel("token-mixing FLOPs（d=768）")
axes[0].set_title("平方 vs 线性：n 越大差距越悬殊")
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3, which="both")

axes[1].plot(np.sort(sv_ReF)[::-1], label="Re(DFT)，奇异值全 1", color="#2f855a")
axes[1].plot(np.sort(sv_A)[::-1], label="softmax 注意力", color="#2b6cb0")
axes[1].set_yscale("log")
axes[1].set_xlabel("奇异值序号")
axes[1].set_ylabel("奇异值")
axes[1].set_title("Re(DFT) 是固定投影，注意力是收缩的概率混合")
axes[1].legend()
axes[1].grid(alpha=0.3, which="both")

plt.tight_layout()
fig_path = os.path.join(out_dir, "fig_07_20_non_transformer.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print("\n图已保存：fig_07_20_non_transformer.png")
