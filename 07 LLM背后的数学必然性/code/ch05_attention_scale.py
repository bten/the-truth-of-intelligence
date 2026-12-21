# -*- coding: utf-8 -*-
r"""
从梯度最大化看 Attention 的 Scale：$1/\sqrt{d}$ 只是起点
参考：苏剑林《从梯度最大化看Attention的Scale操作》
      https://spaces.ac.cn/archives/9812

四个数值事实：
  1) Softmax 雅可比的 L1 范数满足 (1/2)||dp/ds||_1 = alpha(1 - sum p_i^2)，
     该恒等式与有限差分吻合；
  2) 梯度目标随 alpha 先增后减，alpha -> 0 与 alpha -> inf 两端都消失；
  3) 对标准正态 score，最优 alpha 约在 2 ~ 3 之间，近似 0.84*sqrt(log n)；
  4) 对 d=128 的余弦 score，最优 alpha 约为 25 ~ 35，近似 3.5*log n。

运行：python ch05_attention_scale.py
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
    plt.rcParams['mathtext.fontset'] = 'dejavusans'
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(0)


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def grad_norm(s, alpha):
    """目标函数 alpha * (1 - sum p_i^2)，即 (1/2)||dp/ds||_1"""
    p = softmax(alpha * s)
    return alpha * (1 - (p ** 2).sum())


# ---------- 1. 雅可比恒等式的数值验证 ----------
s = rng.standard_normal(8)
for alpha in (0.5, 1.0, 2.0):
    p = softmax(alpha * s)
    J = np.zeros((8, 8))
    h = 1e-6
    for j in range(8):
        sp, sm = s.copy(), s.copy()
        sp[j] += h
        sm[j] -= h
        J[:, j] = (softmax(alpha * sp) - softmax(alpha * sm)) / (2 * h)
    print("=== alpha = %.1f：0.5*||J||_1 = %.8f，alpha(1-sum p^2) = %.8f，"
          "解析式 alpha(p_i d_ij - p_i p_j) 偏差 %.2e"
          % (alpha, 0.5 * np.abs(J).sum(), grad_norm(s, alpha),
             np.abs(J - alpha * (np.diag(p) - np.outer(p, p))).max()))

# ---------- 2. 标准正态 score 的最优 alpha ----------
print("\n=== 标准正态 score：最优 alpha 与 n 的关系 ===")


def best_alpha(logg, ns, grid):
    """logg 为 log E[e^{a s}] 的函数，目标 a(1 - e^{logg(2a)-2logg(a)}/n)"""
    vals = []
    for a in grid:
        vals.append(a * (1 - np.exp(logg(2 * a) - 2 * logg(a) - np.log(ns))))
    vals = np.array(vals)
    return grid[vals.argmax()], vals.max()


grid_n = np.linspace(0.05, 6.0, 600)
logg_norm = lambda a: 0.5 * a ** 2                     # 正态分布的解析结果
for ns in (50, 100, 500, 1000, 5000, 10000, 20000):
    a_opt, _ = best_alpha(logg_norm, ns, grid_n)
    print("n = %5d: alpha* = %.3f, 0.84*sqrt(log n) = %.3f"
          % (ns, a_opt, 0.84 * np.sqrt(np.log(ns))))
print("n = 4096 时：alpha = 1 的目标值 = %.4f，最优值 = %.4f（提升 %.2f 倍）"
      % (grad_norm(rng.standard_normal(4096), 1.0),
         best_alpha(logg_norm, 4096, grid_n)[1],
         best_alpha(logg_norm, 4096, grid_n)[1] / grad_norm(rng.standard_normal(4096), 1.0)))

# ---------- 3. 余弦 score（d = 128） ----------
print("\n=== d = 128 的夹角余弦 score：最优 alpha 与 n 的关系 ===")
dd = 128
U = rng.standard_normal((80000, dd))
W = rng.standard_normal((80000, dd))
cos = (U * W).sum(1) / np.linalg.norm(U, axis=1) / np.linalg.norm(W, axis=1)


def logg_raw(a):
    m = (a * cos).max()
    return m + np.log(np.exp(a * cos - m).mean())


_ag = np.linspace(0.0, 170.0, 341)
_lg = np.array([logg_raw(a) for a in _ag])
logg_cos = lambda a: np.interp(a, _ag, _lg)   # 预先在网格上求值再插值

grid_c = np.linspace(1.0, 80.0, 800)
for ns in (100, 500, 1000, 5000, 10000):
    a_opt, _ = best_alpha(logg_cos, ns, grid_c)
    print("n = %5d: alpha* = %.2f, 3.5*log n = %.2f" % (ns, a_opt, 3.5 * np.log(ns)))

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))

alphas = np.linspace(0.05, 6, 300)
for ns in (100, 1000, 10000):
    axes[0].plot(alphas, [a * (1 - np.exp(a ** 2) / ns) for a in alphas], label="n = %d" % ns)
axes[0].set_xlabel("alpha")
axes[0].set_ylabel("梯度目标 alpha(1 - sum p^2)")
axes[0].set_title("梯度随 scale 先增后减")
axes[0].set_ylim(-0.2, 2.8)
axes[0].legend()
axes[0].grid(alpha=0.3)

ns_arr = np.array([50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000])
a_arr = np.array([best_alpha(logg_norm, n, grid_n)[0] for n in ns_arr])
axes[1].semilogx(ns_arr, a_arr, "o-", label="数值最优 alpha*")
axes[1].semilogx(ns_arr, 0.84 * np.sqrt(np.log(ns_arr)), "r--", label="0.84 sqrt(log n)")
axes[1].axhline(1.0, color="gray", ls=":", label="alpha = 1（即 1/sqrt(d)）")
axes[1].set_xlabel("序列长度 n")
axes[1].set_ylabel("最优 alpha")
axes[1].set_title("正态 score：alpha* 约 2 到 3")
axes[1].legend()
axes[1].grid(alpha=0.3)

ns_c = np.array([100, 200, 500, 1000, 2000, 5000, 10000])
a_c = np.array([best_alpha(logg_cos, n, grid_c)[0] for n in ns_c])
axes[2].semilogx(ns_c, a_c, "o-", label="数值最优 alpha*")
axes[2].semilogx(ns_c, 3.5 * np.log(ns_c), "r--", label="3.5 log n")
axes[2].set_xlabel("序列长度 n")
axes[2].set_ylabel("最优 alpha")
axes[2].set_title("余弦 score（d=128）：alpha* 约 25 到 35")
axes[2].legend()
axes[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_07_05_attention_scale.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_05_attention_scale.png")
