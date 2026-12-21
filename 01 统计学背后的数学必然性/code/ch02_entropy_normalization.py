# -*- coding: utf-8 -*-
"""
概率分布的熵归一化（Entropy Normalization）
  - 幂次变换 p_i -> p_i^gamma / sum_i p_i^gamma 保持大小顺序不变；
  - gamma -> 0 时趋于均匀分布（熵 log n），gamma -> inf 时趋于 one-hot（熵 0）；
  - 熵关于 gamma 单调递减，给定目标熵 H*，用牛顿法迭代求解 gamma；
  - 若 p = softmax(z)，幂次变换等价于 logits 温度缩放 softmax(gamma * z)。

参考：苏剑林《概率分布的熵归一化（Entropy Normalization）》
      https://spaces.ac.cn/archives/8829

运行：python ch02_entropy_normalization.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(8829)


def entropy(p):
    """香农熵 H(p) = -sum p_i log p_i。"""
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def power_norm(p, gamma):
    """幂次变换后重新归一化。"""
    q = np.power(np.asarray(p, dtype=float), gamma)
    return q / q.sum()


def newton_entropy(p, H_target, iters=30, tol=1e-10):
    """
    对 gamma 做牛顿迭代。把当前分布记为 q，考察 q^s 归一化后的熵：
        H_s ~ H_1 + (H_1^2 - E_q[(log q)^2]) (s - 1)，
    于是 s = 1 + (H* - H_1) / (H_1^2 - E_q[(log q)^2])，
    再令 q <- q^s，总指数按 s 累乘。由于系数恒 <= 0，这一步总是朝目标熵移动。
    """
    q = np.asarray(p, dtype=float).copy()
    total, hist = 1.0, []
    for _ in range(iters):
        H = entropy(q)
        hist.append(H)
        if abs(H - H_target) < tol:
            break
        slope = H ** 2 - float((q * np.log(q) ** 2).sum())
        step = 1.0 + (H_target - H) / slope
        step = max(step, 1e-4)
        total *= step
        q = power_norm(q, step)
    return total, hist, q


n = 10
p = rng.random(n) ** 2 + 0.02
p = p / p.sum()
Hmax = np.log(n)

print("n = %d，最大熵 log n = %.6f，原始分布熵 = %.6f" % (n, Hmax, entropy(p)))

print("\n目标熵         迭代步数   总指数 gamma   实际熵        误差")
results = {}
for frac in (0.2, 0.4, 0.6, 0.8, 0.95):
    H_target = frac * Hmax
    total, hist, q = newton_entropy(p, H_target)
    H_final = entropy(q)
    results[frac] = (total, hist)
    print("%.2f*log n      %2d        %10.4f   %.6f   %+.2e"
          % (frac, len(hist), total, H_final, H_final - H_target))

# 单调性检查：熵必须随 gamma 严格递减
gammas = np.linspace(0.05, 12.0, 400)
Hs = np.array([entropy(power_norm(p, g)) for g in gammas])
print("\n单调性检查：熵随 gamma 递减，违例次数 = %d" % int(np.sum(np.diff(Hs) > 1e-12)))

# 与 softmax 温度缩放的等价性：p = softmax(z) 时，p^gamma 归一化 == softmax(gamma*z)
z = rng.normal(size=n) * 2.0
s = np.exp(z - z.max())
s = s / s.sum()
gamma0 = 2.5
q_power = power_norm(s, gamma0)
q_temp = np.exp(gamma0 * z - (gamma0 * z).max())
q_temp = q_temp / q_temp.sum()
print("softmax(z) 幂次变换 vs softmax(gamma*z)：最大偏差 = %.2e"
      % np.abs(q_power - q_temp).max())

# 迭代收敛细节（目标 0.4*log n）
_, hist_demo = results[0.4]
print("目标 0.4*log n 时，前 4 次迭代的熵：", np.round(hist_demo[:4], 6))

# 熵控制的稀疏性：最大概率随目标熵下降而上升
for frac in (0.9, 0.5, 0.2):
    g, _, q = newton_entropy(p, frac * Hmax, iters=30)
    print("目标熵 %.1f*log n -> 最大概率 %.4f，有效支撑数 exp(H) = %.2f"
          % (frac, q.max(), np.exp(entropy(q))))

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

axes[0].semilogx(gammas, Hs, 'b-', lw=2, label='H(p$^\\gamma$ / $\\sum$p$^\\gamma$)')
axes[0].set_xticks([0.05, 0.1, 0.5, 1.0, 5.0, 12.0])
axes[0].set_xticklabels(['0.05', '0.1', '0.5', '1', '5', '12'])
for frac in (0.2, 0.4, 0.6, 0.8, 0.95):
    axes[0].axhline(frac * Hmax, color='gray', ls='--', lw=0.8)
    axes[0].text(12.5, frac * Hmax, '%.1f log n' % frac, fontsize=8, va='center')
axes[0].set_xlabel('幂次 $\\gamma$（对数坐标）')
axes[0].set_ylabel('熵 H')
axes[0].set_title('熵关于 $\\gamma$ 单调递减，可覆盖 $[0,\\log n]$')
axes[0].legend(loc='lower left')
axes[0].grid(alpha=0.3)

for frac in (0.2, 0.4, 0.6, 0.8, 0.95):
    axes[1].plot(np.arange(1, len(results[frac][1]) + 1), results[frac][1],
                 'o-', ms=4, label='目标 %.2f$\\log n$' % frac)
    axes[1].axhline(frac * Hmax, color='gray', ls=':', lw=0.8)
axes[1].set_xlabel('迭代次数')
axes[1].set_ylabel('当前熵 H')
axes[1].set_title('牛顿迭代数步内收敛到目标熵')
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('fig_01_02_entropy_normalization.png', dpi=150, bbox_inches='tight')
print("\n图片已保存：fig_01_02_entropy_normalization.png")
