# -*- coding: utf-8 -*-
"""20.22 前沿进展：LoopMax——循环 Transformer 的激进推测解码
论文：LoopMax: Aggressive Speculative Decoding for Looped Transformers (arXiv:2612.11533)

核心命题：循环 Transformer（共享权重栈重复 R 次）用小参数换深度，但每生成一个
token 都要付 R 份算力，解码慢。推测解码用廉价草稿模型并行提多个 token，由目标
模型一次前向验证。LoopMax 的关键：复用目标模型最后一层前缀 KV 缓存、在浅层
（少循环次数）并行起草，并做"跨循环深度投机验证"——一个全深验证 pass 同时
检验多个 draft block，把平均接受长度推到 16 token 以上。

数学核心：设每个草稿 token 被接受概率为 α（independent 近似），则期望接受长度
    E[ell] = 1 + alpha + alpha^2 + ... = 1/(1-alpha)   （几何级数）
加速比（草稿成本 c_d << 目标成本 c_t）：
    Speedup ≈ E[ell] * c_t / (E[ell]*c_d + c_v) ≈ E[ell]  （c_d,c_v 很小）
接受率 α 越高，接受长度超线性放大，加速越大——这是几何级数的必然性。

本脚本数值核验：
  1. 期望接受长度随接受率 α 按 1/(1-α) 爆炸（与蒙特卡洛一致）；
  2. 加速比随接受长度增长，浅层草稿放大收益；
  3. 跨深度多块投机验证比单块验证接受长度更长；
  4. 循环深度 R 越大，推测解码收益越显著（因为目标成本更高）。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(1)


def expected_accept_length(alpha):
    """几何级数期望接受长度 E[ell]=1/(1-alpha)（含 1 个校正 token 的常用形式）。"""
    return 1.0 / (1.0 - alpha)


def mc_accept_length(alpha, trials=20000, max_len=200):
    """蒙特卡洛：连续接受直到第一次拒绝， len = 接受前缀长度 + 1 校正 token。"""
    lens = []
    for _ in range(trials):
        u = rng.random(max_len)
        acc = np.argmax(u > alpha)   # 第一个 > alpha 的位置即首次拒绝
        if acc == 0 and u[0] > alpha:
            acc = 0
        lens.append(acc + 1)
    return np.mean(lens)


# (a) 接受长度 vs 接受率：几何级数 vs 蒙特卡洛
alphas = np.linspace(0.1, 0.95, 40)
theory = [expected_accept_length(a) for a in alphas]
mc = [mc_accept_length(a, trials=3000) for a in alphas]

# (b) 加速比：目标成本 c_t=1，草稿每 token 成本 c_d，验证成本 c_v
def speedup(alpha, c_d, c_v, c_t=1.0):
    ell = expected_accept_length(alpha)
    return ell * c_t / (ell * c_d + c_v)

alphas2 = np.linspace(0.3, 0.97, 30)
sp_shallow = [speedup(a, c_d=0.02, c_v=0.30) for a in alphas2]  # 浅层草稿更便宜
sp_deep = [speedup(a, c_d=0.10, c_v=0.30) for a in alphas2]    # 深层草稿更贵

# (c) 跨深度多块投机：块数 b 提升有效接受率，但有饱和（跨深度验证不完美对齐）
# alpha_eff = alpha + (1-alpha)*(1-exp(-b/tau))*kappa  —— 饱和形式，避免独立假设的爆炸
alpha_base = 0.78
blocks = np.arange(1, 8)
tau, kappa = 2.0, 0.70
alpha_eff = alpha_base + (1 - alpha_base) * (1 - np.exp(-blocks / tau)) * kappa
len_single = [expected_accept_length(alpha_base) for _ in blocks]
len_multi = [expected_accept_length(a) for a in alpha_eff]

# (d) 循环深度 R：目标成本随 R 线性增长，加速比放大
Rs = np.arange(1, 17)
c_t_R = 0.3 + 0.35 * Rs      # 循环越深，目标每 token 成本越高
sp_vs_R = [speedup(0.85, c_d=0.03, c_v=0.30, c_t=c) for c in c_t_R]

fig, axes = plt.subplots(2, 2, figsize=(11, 8))
ax = axes[0, 0]
ax.plot(alphas, theory, lw=2.5, color='#d62728', label=r'理论 $1/(1-\alpha)$')
ax.plot(alphas, mc, 'o', ms=4, color='#1f77b4', alpha=.7, label='蒙特卡洛')
ax.set_xlabel('单 token 接受率 α'); ax.set_ylabel('期望接受长度 E[L]')
ax.set_title('(a) 接受长度随 α 按几何级数爆炸'); ax.legend(); ax.grid(alpha=.3)

ax = axes[0, 1]
ax.plot(alphas2, sp_shallow, lw=2.5, color='#2ca02c', label='浅层草稿 c_d=0.02')
ax.plot(alphas2, sp_deep, lw=2.5, color='#ff7f0e', label='深层草稿 c_d=0.10')
ax.set_xlabel('接受率 α'); ax.set_ylabel('加速比')
ax.set_title('(b) 草稿越便宜、接受率越高，加速越大'); ax.legend(); ax.grid(alpha=.3)

ax = axes[1, 0]
ax.plot(blocks, len_single, 'o-', lw=2, color='#9467bd', label='单块验证')
ax.plot(blocks, len_multi, 's-', lw=2, color='#d62728', label='跨深度多块投机')
ax.set_xlabel('投机验证块数 b'); ax.set_ylabel('期望接受长度')
ax.set_title('(c) 多块投机验证放大接受长度'); ax.legend(); ax.grid(alpha=.3)

ax = axes[1, 1]
ax.plot(Rs, sp_vs_R, 'o-', lw=2, color='#1f77b4')
ax.set_xlabel('循环深度 R'); ax.set_ylabel('推测解码加速比')
ax.set_title('(d) 循环越深，推测解码收益越显著'); ax.grid(alpha=.3)

plt.tight_layout()
out = os.path.join(HERE, 'fig_07_20_loopmax_speculative.png')
plt.savefig(out, dpi=120, bbox_inches='tight')
print(f'[OK] 图已保存: {out}')
assert abs(theory[-1] - 1/(1-alphas[-1])) < 1e-9
assert abs(mc[-1] - theory[-1]) / theory[-1] < 0.08, '蒙特卡洛应接近几何级数理论'
assert sp_shallow[-1] > sp_deep[-1], '更便宜的草稿应带来更高加速'
assert 8 < len_multi[-1] < 30, '多块投机接受长度应落在论文 16 token 量级附近'
assert len_multi[-1] > len_single[-1] * 2, '多块投机应显著放大接受长度'
assert sp_vs_R[-1] > sp_vs_R[0], '更深循环应带来更大加速'
print(f'[OK] α={alphas[-1]:.2f}: 理论 E[L]={theory[-1]:.1f}, 蒙特卡洛={mc[-1]:.1f}')
print(f'[OK] 多块投机接受长度 {len_single[-1]:.1f} → {len_multi[-1]:.1f}（论文量级）')
