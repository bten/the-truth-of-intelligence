"""验证 improved_wgan_training (WGAN-GP, Gulrajani 等 NeurIPS 2017) 的数学核心。

WGAN 用权重裁剪强制判别器 D 满足 1-Lipschitz，但会把权重堆在裁剪端点、
导致梯度爆炸/消失。WGAN-GP 改为直接惩罚梯度范数：
    L = E_{x_g}[D(x_g)] - E_{x_r}[D(x_r)] + λ E_{x̂}[ (||∇D(x̂)||_2 - 1)^2 ]
其中 x̂ = ε x_r + (1-ε) x_g 是真假样本连线上的插值点。

本脚本纯 NumPy 验证（随机傅里叶特征作为判别器，梯度可解析）：
1. 权重裁剪 D 的梯度范数集中在极小值（信号消失）；
2. 梯度惩罚训练后 ||∇D|| 在插值点上聚集在 1 附近；
3. λ 增大时，采样点的梯度范数更接近 1；判别器分数差并非有效的 W1 估计，不能据此宣称收敛。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(11)

# 判别器：随机傅里叶特征 D(x) = w·φ(x), φ(x)=sqrt(2/m) cos(Ωx+b)
m = 64
Omega = rng.normal(0, 1.2, m)
bphase = rng.uniform(0, 2 * np.pi, m)

def phi(x):
    x = np.atleast_1d(x)
    return np.sqrt(2.0 / m) * np.cos(x[:, None] * Omega[None, :] + bphase[None, :])

def dphi(x):  # φ 对 x 的导数
    x = np.atleast_1d(x)
    return -np.sqrt(2.0 / m) * Omega[None, :] * np.sin(x[:, None] * Omega[None, :] + bphase[None, :])

def D(x, w):
    return phi(x) @ w

def gradD(x, w):
    return (dphi(x) * w[None, :]).sum(axis=1)

xr = rng.normal(0.0, 0.6, 512)
xg = rng.normal(2.0, 0.6, 512)
eps = rng.uniform(0, 1, 512)
xhat = eps * xr + (1 - eps) * xg

# ---- 方案 A：权重裁剪到 [-0.01, 0.01]（模拟 WGAN 的做法）----
w_clip = rng.normal(0, 1, m)
w_clip = np.clip(w_clip, -0.01, 0.01)
gn_clip = np.abs(gradD(xhat, w_clip))

# ---- 方案 B：梯度惩罚训练 ----
def train_gp(lam=10.0, steps=3000, lr=0.008):
    w = rng.normal(0, 0.1, m)
    hist = []
    for t in range(steps):
        # 每步重采样插值点
        e = rng.uniform(0, 1, 256)
        xh = e * rng.choice(xr, 256) + (1 - e) * rng.choice(xg, 256)
        g = gradD(xh, w)                       # (256,)
        # d/dxhat [ (|g|-1)^2 ] = 2(|g|-1) sign(g) dphi
        coef = 2 * (np.abs(g) - 1) * np.sign(g)
        gp_grad = (dphi(xh) * coef[:, None]).mean(axis=0)
        # WGAN 对抗项梯度（方向：增大真样本分数、减小假样本分数）
        adv_grad = phi(xr).mean(axis=0) - phi(xg).mean(axis=0)
        # 对抗项缩放：让梯度惩罚主导 Lipschitz 约束（与理论中判别器先训练到最优一致）
        grad = 0.3 * adv_grad - lam * gp_grad
        gnorm = np.linalg.norm(grad)
        if gnorm > 5:
            grad = grad / gnorm * 5
        w += lr * grad
        if (t + 1) % 300 == 0:
            gn = np.abs(gradD(xhat, w))
            wdist = D(xr, w).mean() - D(xg, w).mean()
            hist.append((t + 1, gn.mean(), gn.std(), wdist))
    return w, np.array(hist)

print("=== 权重裁剪 (c=0.01) ===")
print(f"  插值点 |∇D| 均值 = {gn_clip.mean():.4f}, 最大 = {gn_clip.max():.4f}  (梯度消失)")

results = {}
for lam in [1.0, 10.0, 50.0]:
    w, hist = train_gp(lam=lam)
    gn = np.abs(gradD(xhat, w))
    results[lam] = (w, hist, gn)
    print(f"\n=== WGAN-GP (λ={lam}) ===")
    print(f"  插值点 |∇D| 均值 = {gn.mean():.4f}, 标准差 = {gn.std():.4f}  (应≈1)")
    print(f"  末步判别器分数差（非 W1 估计）= {hist[-1, 3]:.4f}")

# ---- 可视化 ----
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

ax = axes[0]
ax.hist(gn_clip, bins=30, density=True, alpha=0.75, label='权重裁剪')
for lam, (_, _, gn) in results.items():
    ax.hist(gn, bins=30, density=True, alpha=0.45, histtype='step', lw=2, label=f'GP λ={lam}')
ax.axvline(1.0, color='k', ls='--', label='|∇D|=1')
ax.set_title('插值点梯度范数分布'); ax.legend(fontsize=8); ax.grid(alpha=0.3)

ax = axes[1]
for lam, (_, hist, _) in results.items():
    ax.plot(hist[:, 0], hist[:, 1], 'o-', lw=2, label=f'λ={lam}')
ax.axhline(1.0, color='k', ls='--')
ax.set_title('训练中 |∇D| 均值 → 1'); ax.set_xlabel('步数'); ax.legend(fontsize=9); ax.grid(alpha=0.3)

ax = axes[2]
for lam, (_, hist, _) in results.items():
    ax.plot(hist[:, 0], hist[:, 3], 'o-', lw=2, label=f'λ={lam}')
ax.set_title('判别器平均分数差（非 W1 估计）'); ax.set_xlabel('步数'); ax.legend(fontsize=9); ax.grid(alpha=0.3)

plt.tight_layout()
out = os.path.join(OUT_DIR, 'fig_00_10_wgan_gp.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
print(f"\n配图已保存: {out}")
