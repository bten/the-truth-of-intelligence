"""
DiVeQ：一种不需要 Aux Loss 的 VQ 训练方案
参考：苏剑林《DiVeQ：一种非常简洁的VQ训练方案》
      https://spaces.ac.cn/archives/11328
      原论文：DiVeQ: Differentiable Vector Quantization Using the Reparameterization Trick

普通 VQ 用 STE 阻断梯度，编码表拿不到梯度，只能额外加 Aux Loss：
      L = ||x - x_hat||^2 + beta||q - sg[z]||^2 + gamma||z - sg[q]||^2
DiVeQ 改写了送入 decoder 的 z_q：
      z_q = z + ||q - z|| * sg[(q - z)/||q - z||]
前向严格等于 q，反向保留 ||q - z|| 的梯度，于是无需 Aux Loss 也能更新编码表。

本脚本用一维/二维玩具数据验证：
  1) STE 且无 Aux Loss：编码表完全不动；
  2) STE + Aux Loss：编码表移动；
  3) DiVeQ-detach：不加 Aux Loss，编码表同样移动，且重构误差接近方案 2。

运行：python ch05_10_diveq.py
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

torch.manual_seed(0)
np.random.seed(0)

# ---------------- 玩具数据：8 个二维簇 ----------------
K_TRUE = 8
centers = np.array([[np.cos(2 * np.pi * k / K_TRUE), np.sin(2 * np.pi * k / K_TRUE)]
                    for k in range(K_TRUE)]) * 3.0
X = torch.tensor(np.concatenate([
    c + 0.15 * np.random.randn(64, 2) for c in centers
]), dtype=torch.float32)  # 512 x 2
N = X.shape[0]
K = 16  # 编码表大小

# 固定初始编码表（三种方案共享，保证可比）
torch.manual_seed(123)
E0 = torch.randn(K, 2) * 2.5


def quantize_z(z, E):
    d = z.unsqueeze(1) - E.unsqueeze(0)          # N x K x 2
    dist2 = (d ** 2).sum(-1)
    idx = dist2.argmin(dim=1)
    q = E[idx]
    return q, idx


def train(mode, steps=600, lr=0.05, beta=0.5):
    E = torch.nn.Parameter(E0.clone())
    opt = torch.optim.Adam([E], lr=lr)
    z = X  # encoder 取恒等，聚焦 VQ 本身
    hist = []
    for t in range(steps):
        opt.zero_grad()
        q, idx = quantize_z(z, E)
        if mode == 'ste':
            zq = z + (q - z).detach()
            loss = ((zq - z) ** 2).sum(-1).mean()
        elif mode == 'aux':
            zq = z + (q - z).detach()
            loss = ((zq - z) ** 2).sum(-1).mean() + beta * ((q - z.detach()) ** 2).sum(-1).mean()
        elif mode == 'diveq':
            r = (q - z).norm(dim=1, keepdim=True)
            direction = ((q - z) / (r + 1e-8)).detach()
            zq = z + r * direction
            loss = ((zq - z) ** 2).sum(-1).mean()
        else:
            raise ValueError(mode)
        if loss.requires_grad:  # STE 无 Aux Loss 时编码表没有梯度
            loss.backward()
            opt.step()
        with torch.no_grad():
            q_eval, idx_eval = quantize_z(z, E)
            mse = ((q_eval - z) ** 2).sum(-1).mean().item()
            cover = len(torch.unique(idx_eval))
        hist.append((loss.item(), mse, cover))
    with torch.no_grad():
        q_final, idx_final = quantize_z(z, E)
        drift = (E - E0).norm().item()
        mse_final = ((q_final - z) ** 2).sum(-1).mean().item()
        cover_final = len(torch.unique(idx_final))
    return E.detach().clone(), np.array(hist), drift, mse_final, cover_final


results = {}
for mode, name in [('ste', 'STE，无 Aux Loss'),
                   ('aux', 'STE + Aux Loss'),
                   ('diveq', 'DiVeQ-detach')]:
    E, hist, drift, mse, cover = train(mode)
    results[mode] = dict(E=E, hist=hist)
    print(f'=== {name} ===')
    print(f'编码表总位移 {drift:.4f} | 末步重构 MSE {mse:.4f} | 使用码字 {cover}/{K}')

# 理论梯度：DiVeQ 下每个被选码字获得沿 (q-z) 的梯度
with torch.no_grad():
    q, idx = quantize_z(X, results['diveq']['E'])
    r = (q - X).norm(dim=1)
    print(f'\nDiVeQ 末端平均 |q-z| = {r.mean().item():.4f}（越小说明码字越贴合数据）')

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

ax = axes[0]
ax.scatter(X[:, 0], X[:, 1], s=8, alpha=0.35, label='数据 z')
ax.scatter(E0[:, 0], E0[:, 1], marker='x', s=80, c='k', label='初始码字')
ax.set_title('初始编码表（16 个码字）')
ax.legend()
ax.grid(alpha=0.3)

ax = axes[1]
E_diveq = results['diveq']['E']
ax.scatter(X[:, 0], X[:, 1], s=8, alpha=0.25, label='数据 z')
ax.scatter(E_diveq[:, 0], E_diveq[:, 1], marker='*', s=120, c='tab:red', label='DiVeQ 码字')
ax.set_title('DiVeQ 训练后：码字贴向数据')
ax.legend()
ax.grid(alpha=0.3)

ax = axes[2]
for mode, label in [('ste', 'STE 无 Aux'), ('aux', 'STE + Aux'), ('diveq', 'DiVeQ')]:
    ax.plot(results[mode]['hist'][:, 1], label=label)
ax.set_xlabel('步数')
ax.set_ylabel('重构 MSE')
ax.set_yscale('log')
ax.set_title('重构误差：DiVeQ 无需 Aux Loss 也能下降')
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('fig_05_10_diveq.png', dpi=150)
print('\n图已保存：fig_05_10_diveq.png')
