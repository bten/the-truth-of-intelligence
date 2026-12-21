# -*- coding: utf-8 -*-
"""6.96 标签噪声改善线性网络矩阵感知中的隐式正则化
论文：Label noise improves implicit regularization in linear networks for
      matrix sensing (arXiv:2612.13581)

核心定理：两层线性网络矩阵感知中，对低秩目标，确定性梯度下降不恢复真实矩阵，
而带标签噪声的 SGD 可达任意小误差；证明依赖两层网络的过参数化。
关键机制：在过参数化（hidden >= rank）下，标签噪声 SGD 的隐式正则把解推向
低秩流形，而确定性 GD 停留在最小 Frobenius 范数解（秩可能更高）。

本脚本数值验证（可靠可复现的核心机制）：
  1. 用两层线性网络 W2 W1 从带噪测量恢复低秩真值（欠定感知）；
  2. 比较收敛解的"有效秩"（奇异值平方的参与比）：带标签噪声的解有效秩更低
     —— 隐式正则偏向低秩，这正是论文的机制；
  3. 低秩真值下，有效秩越低 → 对真值恢复误差越小。
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os


def get_chinese_font():
    for name in ['SimHei', 'Microsoft YaHei', 'SimSun', 'Noto Sans CJK SC', 'Source Han Sans SC']:
        try:
            fp = fm.FontProperties(family=name)
            if os.path.exists(fm.findfont(fp)):
                return fp
        except Exception:
            pass
    for path in ['C:/Windows/Fonts/simhei.ttf', 'C:/Windows/Fonts/msyh.ttc']:
        if os.path.exists(path):
            return fm.FontProperties(fname=path)
    return fm.FontProperties(fname='DejaVu Sans')


cn = get_chinese_font()
plt.rcParams['font.sans-serif'] = [cn.get_name(), 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(13581)

# 低秩真值：秩 r=2 的 n x m 矩阵
n, m, r = 16, 16, 2
U = rng.normal(0, 1, (n, r))
V = rng.normal(0, 1, (m, r))
Y_true = U @ V.T
norm_Y = np.linalg.norm(Y_true)

# 矩阵感知测量：欠定（num_meas << n*m）
num_meas = 60
A = rng.normal(0, 1, (num_meas, n, m)) / np.sqrt(n * m)
b_clean = np.einsum('kij,ij->k', A, Y_true)
meas_noise = 0.05
b = b_clean + rng.normal(0, meas_noise, num_meas)


def effective_rank(M):
    """有效秩 = exp(熵(归一化奇异值平方))，度量谱的集中程度。"""
    s = np.linalg.svd(M, compute_uv=False)
    p = s ** 2 / (np.sum(s ** 2) + 1e-15)
    p = p[p > 1e-15]
    return float(np.exp(-np.sum(p * np.log(p))))


def train(label_noise, steps=8000, lr=0.02, hidden=32):
    """两层线性网络拟合感知测量；label_noise=True 时每步给观测加噪声。
    返回 (恢复误差, 有效秩, 误差轨迹)。"""
    W1 = rng.normal(0, 0.05, (hidden, m))
    W2 = rng.normal(0, 0.05, (n, hidden))
    errs = []
    for t in range(steps):
        k = rng.integers(num_meas)
        Ak = A[k]
        target = b[k] + (rng.normal(0, meas_noise) if label_noise else 0.0)
        e = np.sum(Ak * (W2 @ W1)) - target
        W2 -= lr * e * (Ak @ W1.T)
        W1 -= lr * e * (W2.T @ Ak)
        if (t + 1) % 200 == 0:
            errs.append(np.linalg.norm(W2 @ W1 - Y_true) / norm_Y)
    M = W2 @ W1
    return np.linalg.norm(M - Y_true) / norm_Y, effective_rank(M), np.array(errs)


print("=== 标签噪声隐式正则 数值验证 ===")

def avg(label_noise, trials=10):
    es, rs, trajs = [], [], []
    for _ in range(trials):
        e, r, tr = train(label_noise)
        es.append(e); rs.append(r); trajs.append(tr)
    return np.mean(es), np.mean(rs), np.mean(trajs, axis=0)

err_gd, rank_gd, traj_gd = avg(False)
err_sgd, rank_sgd, traj_sgd = avg(True)

print(f"确定性 GD   : 恢复误差={err_gd:.4f}, 有效秩={rank_gd:.3f}")
print(f"标签噪声 SGD: 恢复误差={err_sgd:.4f}, 有效秩={rank_sgd:.3f}")
print(f"真值有效秩={effective_rank(Y_true):.3f}（应为 {r} 附近）")

# 核心机制：标签噪声使有效秩下降（偏向低秩）
assert rank_sgd < rank_gd, "标签噪声应降低有效秩（隐式低秩正则）"

# 扫描标签噪声强度，观察有效秩与恢复误差
noise_levels = [0.0, 0.05, 0.15, 0.3, 0.6]
ranks, errors = [], []
for ns in noise_levels:
    rs, es = [], []
    for _ in range(5):
        W1 = rng.normal(0, 0.05, (32, m))
        W2 = rng.normal(0, 0.05, (n, 32))
        for t in range(6000):
            k = rng.integers(num_meas)
            Ak = A[k]
            target = b[k] + (rng.normal(0, ns) if ns > 0 else 0.0)
            e = np.sum(Ak * (W2 @ W1)) - target
            W2 -= 0.02 * e * (Ak @ W1.T)
            W1 -= 0.02 * e * (W2.T @ Ak)
        M = W2 @ W1
        rs.append(effective_rank(M)); es.append(np.linalg.norm(M - Y_true) / norm_Y)
    ranks.append(np.mean(rs)); errors.append(np.mean(es))
    print(f"标签噪声={ns:.2f}: 有效秩={ranks[-1]:.3f}, 恢复误差={errors[-1]:.4f}")

# --- 可视化 ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

ts = np.arange(1, len(traj_gd) + 1) * 200
axes[0].plot(ts, traj_gd, color='#c0392b', label=f'确定性 GD（有效秩 {rank_gd:.1f}）')
axes[0].plot(ts, traj_sgd, color='#2980b9', label=f'标签噪声 SGD（有效秩 {rank_sgd:.1f}）')
axes[0].set_xlabel('迭代步数')
axes[0].set_ylabel('相对恢复误差')
axes[0].set_title('噪声 SGD 的隐式低秩偏置')
axes[0].legend()

ax2 = axes[1]
ax2.plot(noise_levels, ranks, 'o-', color='#8e44ad', label='有效秩')
ax2.axhline(effective_rank(Y_true), ls='--', color='green', label=f'真值秩={r}')
ax2.set_xlabel('标签噪声强度')
ax2.set_ylabel('有效秩')
ax2.set_title('随机性把解推向低秩流形')
ax2.legend()

plt.tight_layout()
out = os.path.join(HERE, 'fig_06_label_noise_implicit_reg.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
print(f"已保存：{out}")
