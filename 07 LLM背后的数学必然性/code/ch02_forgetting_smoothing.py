# -*- coding: utf-8 -*-
"""
基于遗忘假设的平滑公式：把一个字的记忆量看成"每次出现 +1、每个出现周期按 β 衰减"，
稳态记忆量 A = 1/(1-β)；取出现周期 N/F、衰减 β = α^{N/F}，就得到
平滑频数 F_hat = N(1-α)/(1-α^{N/F})，再把参数换成"零频词分到的质量" γ = N(1-α)，
并令 N→∞ 得 F_hat ≈ γ/(1-e^{-γ/F})，其泰勒展开为 F + γ/2 + γ²/(12F)。
（苏剑林《基于遗忘假设的平滑公式》 https://spaces.ac.cn/archives/4182）

脚本核验四件事：

1. 递推 A_{n+1}=βA_n+1 的通解 (1-β^n)/(1-β) 与极限 1/(1-β)；
2. 归一化条件 F=N 时 F_hat=N，且 F→0 时 F_hat→γ（零频词也分到质量）；
3. 指数近似 γ/(1-e^{-γ/F}) 与有限 N 公式的差距随 N 衰减；
4. 泰勒展开 F+γ/2+γ²/(12F) 的误差，以及"平滑增益"只对低频词显著。

运行：python ch02_forgetting_smoothing.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.ticker import FuncFormatter

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"
try:
    fm.fontManager.addfont("C:/Windows/Fonts/simhei.ttf")
    plt.rcParams["font.sans-serif"] = ["SimHei"]
except Exception:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

out_dir = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------------
# 平滑频数：有限 N 的精确式与 N→∞ 的指数近似
# ----------------------------------------------------------------------
N = 10000          # 语料总字数
V = 5000           # 字表大小
GAMMA = 1.0        # 零频词分到的频数（唯一参数）
alpha = 1.0 - GAMMA / N


def fhat(F, gamma=GAMMA, total=N):
    """γ/(1-(1-γ/N)^{N/F})；F=0 取极限 γ。用 expm1/log1p 避免 F≫N 时的抵消。"""
    F = np.asarray(F, dtype=float)
    out = np.full(F.shape, float(gamma))
    pos = F > 0
    log_base = np.log1p(-gamma / total)
    denom = -np.expm1((total / F[pos]) * log_base)
    out[pos] = gamma / denom
    return out


def fhat_exp(F, gamma=GAMMA):
    """N→∞ 极限 γ/(1-e^{-γ/F})；F=0 取极限 γ。"""
    F = np.asarray(F, dtype=float)
    out = np.full(F.shape, float(gamma))
    pos = F > 0
    with np.errstate(over="ignore"):
        out[pos] = gamma / (1.0 - np.exp(-gamma / F[pos]))
    return out


# ----------------------------------------------------------------------
# 1. 递推 A_{n+1} = βA_n + 1
# ----------------------------------------------------------------------
print("=== 记忆量递推 A_{n+1}=βA_n+1：通解与极限 ===")
rec = {}
for beta in [0.5, 0.9, 0.99]:
    A = np.zeros(201)
    for n in range(1, 201):
        A[n] = beta * A[n - 1] + 1.0
    closed = (1.0 - beta ** np.arange(201)) / (1.0 - beta)
    rec[beta] = A
    print("β=%.2f：A_50=%.10f，通解=%.10f，极限 1/(1-β)=%.4f，"
          "通解最大误差 %.2e" % (beta, A[50], closed[50], 1.0 / (1 - beta),
                               np.abs(A - closed).max()))

# ----------------------------------------------------------------------
# 2. 归一化与两个端点
# ----------------------------------------------------------------------
print("\n=== 归一化：F=N 映射到 N，F→0 映射到 γ ===")
print("α = 1-γ/N = %.8f" % alpha)
print("F=N 时 F_hat = %.6f（应等于 %d）" % (float(fhat(N)), N))
print("F→0 时 F_hat = %.6f（应等于 γ=%.1f）" % (float(fhat(1e-9)), GAMMA))

print("\n=== 低频档位表（N=%d，γ=%.1f） ===" % (N, GAMMA))
Fs = [0, 1, 2, 3, 5, 10, 50, 100, 1000]
print("F  %10s %10s %10s %10s" % ("F_hat", "增益", "指数近似", "加一平滑"))
for F in Fs:
    fh = float(fhat(F))
    fe = float(fhat_exp(F))
    lap = (F + 1.0) / (N + V) * N     # 加一平滑折算回"等效频数"
    print("%-4d %10.4f %10.4f %10.4f %10.4f" % (F, fh, fh - F, fe, lap))

# ----------------------------------------------------------------------
# 3. 指数近似：误差如何随 N 消失
# ----------------------------------------------------------------------
print("\n=== 指数近似的误差（γ=1，F=1） ===")
for tot in [100, 1000, 10000, 100000, 1000000]:
    e = abs(float(fhat(1.0, total=tot)) - float(fhat_exp(1.0)))
    print("N=%7d：|精确-近似| = %.6f" % (tot, e))

# ----------------------------------------------------------------------
# 4. 泰勒展开与平滑增益
# ----------------------------------------------------------------------
print("\n=== 泰勒展开 F+γ/2+γ²/(12F)：对照 N→∞ 的极限式（γ=1） ===")
for F in [0.5, 1, 2, 5, 10, 100]:
    limit = float(fhat_exp(F))
    tay = F + GAMMA / 2.0 + GAMMA ** 2 / (12.0 * F)
    print("F=%5.1f：极限式 %.6f，泰勒 %.6f，相对误差 %.2e"
          % (F, limit, tay, abs(tay - limit) / limit))

grid = np.logspace(-2, np.log10(N), 4000)   # 频数不可能超过总字数 N
gain = fhat(grid) - grid
print("\n增益：F=0.01 时 %.4f，F=1 时 %.4f，F=100 时 %.4f，F=N 时 %.4f"
      % (float(fhat(0.01) - 0.01), float(fhat(1.0) - 1.0),
         float(fhat(100.0) - 100.0), float(fhat(N) - N)))
print("增益的两个渐近：F→0 时趋于 γ=%.1f，F≫γ 时趋于 γ/2=%.1f"
      % (GAMMA, GAMMA / 2.0))
print("单调性检查：F_hat 在 $[0.01, N]$ 上不减 = %s"
      % bool(np.all(np.diff(fhat(grid)) >= -1e-12)))
print("自洽性：零频词总注入质量 V·γ=%.0f，占语料 %.2f%%；γ 的上界 N/V=%.2f"
      % (V * GAMMA, 100.0 * V * GAMMA / N, N / float(V)))

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5))
plain = FuncFormatter(lambda v, pos: ("%g" % v))

ax = axes[0]
for g, c in [(0.5, "#805ad5"), (1.0, "#2b6cb0"), (5.0, "#c53030")]:
    ax.loglog(grid, fhat(grid, gamma=g), lw=2, color=c, label="γ=%.1f" % g)
ax.loglog(grid, grid, "--", color="0.5", lw=1, label="恒等 $F$")
ax.set_xlabel("观测频数 $F$")
ax.set_ylabel("平滑频数 $\\hat F$")
ax.set_title("低频被抬高，$F\\to0$ 时趋于 $\\gamma$")
ax.xaxis.set_major_formatter(plain)
ax.yaxis.set_major_formatter(plain)
ax.legend(fontsize=8)
ax.grid(alpha=0.25, which="both")

ax = axes[1]
ax.semilogx(grid, fhat(grid) - grid, color="#2b6cb0", lw=2, label="有限 $N$")
ax.semilogx(grid, fhat_exp(grid) - grid, "-.", color="#2f855a", lw=1.4,
            label="$N\\to\\infty$ 极限式")
big = grid >= 1.0        # 泰勒展开只在 F≫γ 时有效
ax.semilogx(grid[big], GAMMA / 2 + GAMMA ** 2 / (12 * grid[big]), "--",
            color="#c53030", lw=1.2, label=r"$\gamma/2+\gamma^2/(12F)$")
ax.axhline(GAMMA / 2, color="0.5", ls=":", lw=1)
ax.set_xlabel("观测频数 $F$")
ax.set_ylabel("平滑值高出观测值的量")
ax.xaxis.set_major_formatter(plain)
ax.set_ylim(0.0, 1.15)
ax.set_title("低频被抬高，增益按 $1/F$ 衰减，$F=N$ 处归零")
ax.legend(fontsize=7.5)
ax.grid(alpha=0.25)

ax = axes[2]
for beta, c in [(0.5, "#2b6cb0"), (0.9, "#dd6b20"), (0.99, "#c53030")]:
    ax.plot(np.arange(0, 201, 5), rec[beta][0:201:5], "o-", ms=2.5, color=c,
            label=r"$\beta=%.2f$" % beta)
    ax.axhline(1.0 / (1 - beta), color=c, ls="--", lw=1, alpha=0.6)
ax.set_xlabel("周期数 $n$")
ax.set_ylabel("记忆量 $A_n$")
ax.set_title("$A_n\\to 1/(1-\\beta)$：遗忘决定稳态")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_07_02_forgetting_smoothing.png"),
            dpi=150, bbox_inches="tight")
plt.close()
print("\n图已保存：fig_07_02_forgetting_smoothing.png")
