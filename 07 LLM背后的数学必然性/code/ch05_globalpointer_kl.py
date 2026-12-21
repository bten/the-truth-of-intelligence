# -*- coding: utf-8 -*-
"""
GlobalPointer 下的"KL 散度"：对称散度在 logits 上的内积形式
参考：苏剑林《GlobalPointer下的"KL散度"应该是怎样的？》
      https://spaces.ac.cn/archives/9039

对称 KL 散度可以完全用 logits 表示：
  D(p,q) = KL(p||q) + KL(q||p) = Σ (p_i - q_i)(s_i - t_i) = <f(s)-f(t), s-t>。
GlobalPointer 的多标签 logits 用 sigmoid 代替 softmax，于是
  D(s,t) = Σ (σ(s_i) - σ(t_i))(s_i - t_i)，
它恰好等于逐位置二元 KL 之和。脚本验证这两个恒等式。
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

rng = np.random.default_rng(0)


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def kl(p, q):
    return np.sum(p * np.log((p + 1e-300) / (q + 1e-300)))


def sym_kl(p, q):
    return kl(p, q) + kl(q, p)


m = 8
s = rng.standard_normal(m) * 2
t = rng.standard_normal(m) * 2
p, q = softmax(s), softmax(t)

D_direct = sym_kl(p, q)
D_inner = float(np.dot(p - q, s - t))
print("=== 恒等式一：softmax 版的对称 KL ===")
print("  直接算 KL(p||q)+KL(q||p) = %.10f" % D_direct)
print("  内积形式 <p-q, s-t>      = %.10f，绝对偏差 %.2e"
      % (D_inner, abs(D_direct - D_inner)))

D_sig = float(np.sum((sigmoid(s) - sigmoid(t)) * (s - t)))
D_bin = sum(sym_kl(np.array([sigmoid(si), 1 - sigmoid(si)]),
                   np.array([sigmoid(ti), 1 - sigmoid(ti)])) for si, ti in zip(s, t))
print("\n=== 恒等式二：sigmoid 版与逐位置二元 KL ===")
print("  Σ(σ(s_i)-σ(t_i))(s_i-t_i) = %.10f" % D_sig)
print("  逐位置二元对称 KL 之和     = %.10f，绝对偏差 %.2e" % (D_bin, abs(D_sig - D_bin)))

print("\n=== 两种形式不可混用 ===")
print("  GlobalPointer 的 logits 上：softmax 版 D = %.4f，sigmoid 版 D = %.4f"
      % (sym_kl(softmax(s), softmax(t)), D_sig))
shift = 3.0
print("  所有 logits 同加 %.1f：softmax 版 D = %.4f（不变），sigmoid 版 D = %.4f（变化 %.1f%%）"
      % (shift, sym_kl(softmax(s + shift), softmax(t + shift)),
         float(np.sum((sigmoid(s + shift) - sigmoid(t + shift)) * (s - t))),
         100 * (np.sum((sigmoid(s + shift) - sigmoid(t + shift)) * (s - t)) - D_sig) / D_sig))

# ---------- 绘图 ----------
eps = np.linspace(0, 1.5, 60)
d = rng.standard_normal(m)
D_sof = [sym_kl(softmax(s), softmax(s + e * d)) for e in eps]
D_sig = [np.sum((sigmoid(s + e * d) - sigmoid(s)) * (e * d)) for e in eps]

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
axes[0].plot(eps, D_sof, label="softmax 版（对称 KL）")
axes[0].plot(eps, D_sig, "--", label="sigmoid 版（GlobalPointer）")
axes[0].set_xlabel("扰动强度 ε（s → s + ε·Δ）")
axes[0].set_ylabel("对称散度 D")
axes[0].set_title("两种散度都随扰动近似二次增长")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].bar(range(m), (sigmoid(s) - sigmoid(t)) * (s - t),
            label="逐位置贡献 (σ(s_i)-σ(t_i))(s_i-t_i)")
axes[1].axhline(0, color="gray", lw=0.8)
axes[1].set_xlabel("位置 i")
axes[1].set_ylabel("对 D 的贡献")
axes[1].set_title("总散度 = 逐位置二元 KL 之和")
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig("fig_07_05_globalpointer_kl.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_05_globalpointer_kl.png")
