"""5.9.11 RwR: 用 HR-LR 特征亲和 oracle 核直接监督上采样器（教学验算）。
来源 arXiv:2612.36271
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(20261224)
N_HR, N_LR, D = 192, 48, 8
# HR 语义特征：4 个语义簇
centers = rng.normal(size=(4, D))
center_id = rng.integers(0, 4, N_HR)
phi_hr = centers[center_id] + 0.35 * rng.normal(size=(N_HR, D))
# 局部空间坐标（RGB/外观捷径与语义无关）
pos_hr = rng.uniform(0, 1, (N_HR, 2))
# 每个 LR 位置由附近若干 HR 位置的语义平均得到；center_lr 为其空间中心
center_lr = rng.integers(0, N_HR, N_LR)
assign = rng.integers(0, N_HR, (N_LR, 6))
phi_lr = np.array([phi_hr[a].mean(axis=0) for a in assign]) + 0.10 * rng.normal(size=(N_LR, D))
rgb_hr = rng.normal(size=(N_HR, 3))          # 外观捷径

def softmax_rows(z, tau=4.0):
    z = (z - z.max(axis=1, keepdims=True)) / tau
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

# oracle 核：由 HR-LR 语义亲和给出
K_star = softmax_rows(phi_lr @ phi_hr.T)
# 输出重建监督常用核：空间邻近或 RGB 外观（语义无关）
dist2 = ((pos_hr[None, :, :] - pos_hr[center_lr][:, None, :]) ** 2).sum(axis=2)
K_recon = softmax_rows(-dist2, tau=0.5)
K_rgb = softmax_rows(phi_lr[:, :3] @ rgb_hr.T, tau=0.5)
# 直接核监督：以 K_star 为目标、加噪后学习得到的核
K_sup = K_star + 0.01 * rng.normal(size=K_star.shape)
K_sup = np.clip(K_sup, 0, None); K_sup /= K_sup.sum(axis=1, keepdims=True)

def semantic_error(K):
    # 用核聚合 HR 语义，与真实 LR 语义的相对误差
    pred = K @ phi_hr
    return float(np.mean(np.linalg.norm(pred - phi_lr, axis=1) / (np.linalg.norm(phi_lr, axis=1) + 1e-9)))

err_star, err_sup, err_recon, err_rgb = map(semantic_error, [K_star, K_sup, K_recon, K_rgb])
assert err_star < err_recon and err_star < err_rgb
assert err_sup < err_recon + 0.05 and abs(err_sup - err_star) < 0.05

# 跨 VFM 迁移：换一组语义中心，oracle 核仍优于空间捷径
centers2 = rng.normal(size=(4, D))
phi_hr2 = centers2[center_id] + 0.30 * rng.normal(size=(N_HR, D))
phi_lr2 = np.array([phi_hr2[a].mean(axis=0) for a in assign]) + 0.10 * rng.normal(size=(N_LR, D))
K_star2 = softmax_rows(phi_lr2 @ phi_hr2.T)
assert semantic_error(K_star2) < semantic_error(K_recon)

# 通道相关性：核质量与语义一致性的关系
ks = np.linspace(0, 1, 11)
mix_err = [semantic_error((1 - a) * K_recon + a * K_star) for a in ks]
assert mix_err[-1] < mix_err[0]

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout='constrained')
axes[0].bar(['oracle', 'kernel-sup', 'recon', 'RGB'], [err_star, err_sup, err_recon, err_rgb],
            color=['#166075', '#47a18a', '#db753a', '#999999'])
axes[0].set(ylabel='Relative semantic error', title='(a) Direct kernel vs reconstruction')
axes[0].grid(alpha=.3, axis='y')
axes[1].plot(ks, mix_err, 'o-', color='#166075')
axes[1].set(xlabel='Oracle kernel weight', ylabel='Relative semantic error', title='(b) Kernel quality drives fidelity')
axes[1].grid(alpha=.3)

fig.savefig(Path(__file__).with_name('fig_05_10_rwr_oracle_kernel.png'), dpi=150)
print('[OK] semantic error oracle:', round(err_star, 3), 'kernel-sup:', round(err_sup, 3),
      'recon:', round(err_recon, 3), 'RGB:', round(err_rgb, 3))
print('[OK] cross-VFM oracle:', round(semantic_error(K_star2), 3), '< recon:', round(semantic_error(K_recon), 3))
