# -*- coding: utf-8 -*-
"""
ch08_flatnce_float_error.py

对比学习小批次失效的浮点解释（FlatNCE, https://spaces.ac.cn/archives/8586）

InfoNCE:
    L = -log( e^{s_t} / (e^{s_t} + Σ_{i≠t} e^{s_i}) ) = log(1 + ξ),
    ξ = Σ_{i≠t} e^{s_i - s_t}

训练充分后 s_i - s_t 已经很负，ξ -> 0+，于是 log(1+ξ) ≈ 0，
正样本方向的梯度 ∂L/∂s_t = 1 - p_t 是两个几乎相等的数相减。
在 float32 下当 ξ 小于机器精度时，1 + ξ 直接被舍入成 1，
损失恒为 0、梯度恒为 0，训练信号被浮点分辨率吞掉。

FlatNCE:
    L_flat = log( Σ_{i≠t} e^{s_i} ) - s_t = log ξ,
    等价于 ξ / sg(ξ)（sg 为 stop_gradient），∂L/∂s_t = -1，
    梯度恒为 O(1)，避免了 1+ξ 中的"大数吃小数"。

本脚本在 float32 下复现该数值现象，并比较两种损失的梯度分辨率。
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # 无界面运行，直接存图
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'

rng = np.random.default_rng(42)
EPS32 = float(np.finfo(np.float32).eps)  # 约 1.19e-7


def make_scores(xi, K, rng):
    """构造 K 个得分：正样本 s_t = 0，负样本使 Σ exp(s_i - s_t) ≈ xi。"""
    n_neg = K - 1
    base = np.log(max(xi, 1e-30) / n_neg)
    noise = rng.normal(0.0, 0.15, n_neg)  # 负样本之间略有差异
    return np.concatenate([[0.0], base + noise]).astype(np.float64)


def info_nce_float32(scores):
    """模拟 float32 下的朴素实现：softmax + 交叉熵，返回 loss 与 ∂L/∂s。"""
    s = scores.astype(np.float32)
    e = np.exp(s - s.max())          # 稳定 softmax
    p = e / e.sum()
    loss = np.float32(-np.log(p[0]))  # = log(1+xi)，xi 很小时被舍入为 0
    grad = p.copy()
    grad[0] -= np.float32(1.0)        # ∂L/∂s_t = 1 - p_t（相近数相减）
    return loss, grad.astype(np.float64)


def flat_nce_float32(scores):
    """FlatNCE：logsumexp 只对负样本做，再减去 s_t。"""
    s = scores.astype(np.float32)
    neg = s[1:]
    m = neg.max()
    lse = np.float32(m + np.log(np.exp(neg - m).sum()))  # 数值稳定
    loss = lse - s[0]
    grad = np.zeros_like(s)
    grad[0] = np.float32(-1.0)        # 精确的 -1，无相消
    grad[1:] = np.exp(neg - m) / np.exp(neg - m).sum()
    return loss, grad.astype(np.float64)


def exact_grad(scores):
    """float64 参考梯度：∂L/∂s_t = p_t - 1，∂L/∂s_i = p_i (i≠t)。"""
    s = scores.astype(np.float64)
    xi = np.exp(s[1:] - s[0]).sum()
    grad = np.empty_like(s)
    grad[0] = -xi / (1.0 + xi)
    grad[1:] = np.exp(s[1:] - s[0]) / (1.0 + xi)
    return grad


def exact_loss(scores):
    xi = np.exp(scores[1:] - scores[0]).sum()
    return np.log1p(xi)


# ---------------------------------------------------------------
# 实验一：扫描 ξ，统计 float32 下损失与梯度的相对误差
# ---------------------------------------------------------------
K = 16
xis = np.logspace(0, -12, 49)
rel_loss_ce = []
rel_grad_ce = []

for xi in xis:
    sc = make_scores(xi, K, rng)
    g_true = exact_grad(sc)
    l_true = exact_loss(sc)

    l_ce, g_ce = info_nce_float32(sc)

    rel_loss_ce.append(abs(l_ce - l_true) / l_true)
    rel_grad_ce.append(np.linalg.norm(g_ce - g_true) / np.linalg.norm(g_true))

# 单独统计 FlatNCE 的梯度相对误差（解析参考：grad_t=-1，负样本 softmax）
rel_grad_flat = []
for xi in xis:
    sc = make_scores(xi, K, rng)
    s = sc.astype(np.float32)
    neg = s[1:]
    q = np.exp(neg - neg.max()) / np.exp(neg - neg.max()).sum()
    g_ref = np.concatenate([[-1.0], q.astype(np.float64)])
    _, g_fl = flat_nce_float32(sc)
    rel_grad_flat.append(np.linalg.norm(g_fl - g_ref) / np.linalg.norm(g_ref))

rel_loss_ce = np.array(rel_loss_ce)
rel_grad_ce = np.array(rel_grad_ce)
rel_grad_flat = np.array(rel_grad_flat)

# 找到 float32 下损失被完全抹平的临界 ξ
crit_idx = np.argmax(rel_loss_ce > 0.5)
xi_crit = xis[crit_idx]

# ---------------------------------------------------------------
# 实验二：不同批次大小 K 下的梯度尺度（ξ 随负样本个数增长）
# ---------------------------------------------------------------
Ks = [8, 64, 512]
grad_norms_ce, grad_norms_flat = [], []
for Kk in Ks:
    # 训练后期：正负样本间隔固定为 20（温度 0.05 下约等于余弦差 1.0）
    sc = np.concatenate([[0.0], np.full(Kk - 1, -20.0)])
    l_ce, g_ce = info_nce_float32(sc)
    l_fl, g_fl = flat_nce_float32(sc)
    grad_norms_ce.append(np.linalg.norm(g_ce))
    grad_norms_flat.append(np.linalg.norm(g_fl))
    if Kk == 8:
        xi8 = np.exp(sc[1:] - sc[0]).sum()

# ---------------------------------------------------------------
# 绘图
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))

ax = axes[0]
ax.loglog(xis, np.maximum(rel_loss_ce, 1e-8), 'o-', color='crimson', lw=2.2,
          ms=4, label='InfoNCE  $\\log(1+\\xi)$（float32）')
ax.axvline(EPS32, color='k', ls='--', lw=1.6, label='float32 机器精度 $\\epsilon$')
ax.set_xlabel('$\\xi=\\sum_{i\\neq t}e^{s_i-s_t}$（对数轴）', fontsize=11)
ax.set_ylabel('损失相对误差 $|\\hat L-L|/L$', fontsize=11)
ax.set_title('ξ 越小，$\\log(1+\\xi)$ 的 float32 相对误差越大', fontsize=12)
ax.grid(True, which='both', alpha=0.25)
ax.legend(fontsize=10, loc='lower left')
ax.set_ylim(1e-8, 3)
ax.invert_xaxis()

ax = axes[1]
ax.loglog(xis, np.minimum(np.maximum(rel_grad_ce, 1e-9), 2.0), 'o-', color='crimson',
          lw=2.2, ms=4, label='InfoNCE  $\\partial L/\\partial s_t=p_t-1$')
ax.loglog(xis, np.maximum(rel_grad_flat, 1e-9), 's-', color='seagreen', lw=2.2,
          ms=4, label='FlatNCE  $\\partial L/\\partial s_t=-1$')
ax.axvline(EPS32, color='k', ls='--', lw=1.6)
ax.axhline(1e-2, color='gray', ls=':', lw=1.5)
ax.text(1e-11, 2e-2, '梯度相对误差 1% 参考线', fontsize=9, color='gray')
ax.set_xlabel('$\\xi$（对数轴）', fontsize=11)
ax.set_ylabel('梯度相对误差', fontsize=11)
ax.set_title('ξ≤ε 时 InfoNCE 梯度误差达 100%，FlatNCE 保持 $10^{-7}$', fontsize=12)
ax.grid(True, which='both', alpha=0.25)
ax.legend(fontsize=10, loc='center left')
ax.invert_xaxis()

plt.tight_layout()
plt.savefig('fig_05_08_02.png', dpi=150)

print('float32 机器精度 eps        : %.3e' % EPS32)
print('损失被抹平的临界 ξ          : %.3e' % xi_crit)
print('ξ=1e-8 时 InfoNCE 梯度误差  : %.3f' % rel_grad_ce[np.argmin(abs(xis - 1e-8))])
print('ξ=1e-8 时 FlatNCE 梯度误差  : %.2e' % rel_grad_flat[np.argmin(abs(xis - 1e-8))])
print('梯度范数 (K=8/64/512) InfoNCE: %s' %
      ', '.join('%.2e' % v for v in grad_norms_ce))
print('梯度范数 (K=8/64/512) FlatNCE: %s' %
      ', '.join('%.2f' % v for v in grad_norms_flat))
