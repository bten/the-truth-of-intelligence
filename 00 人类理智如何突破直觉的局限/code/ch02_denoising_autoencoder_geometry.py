# -*- coding: utf-8 -*-
"""2.22 去噪自编码器的几何理解：流形假设下的切空间投影
论文：A Geometric Understanding of Denoising Autoencoder (arXiv:2611.19653)

核心思想：
在流形假设下，干净数据 x 集中在低维流形 M 上，观测 ẋ = x + ε 是法向扰动。
去噪自编码器学到的映射 D(ẋ) 在噪声小时的行为是：

    D(x+ε) ≈ x + Π_{T_x M} ε + O(||ε||²)

即去噪器保留切向分量、消去法向分量——它做的是把点"投影回流形"的一阶近似。
其 Jacobian J_D(x) ≈ Π_{T_x M}（切空间的正交投影矩阵，幂等、特征值 0/1）。

本脚本数值验证：
  1. 在 2D 平面中的 1D 曲线（S 形）上加各向同性高斯噪声；
  2. 用局部 PCA 构造"理想去噪器"（把点投影到邻域切平面）；
  3. 验证去噪后残差主要是切向的，Jacobian 特征值接近 {1,0}（秩≈流形维数）。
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
    return fm.FontProperties(family='DejaVu Sans')


cn = get_chinese_font()
plt.rcParams['font.sans-serif'] = [cn.get_name(), 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(19653)

# 1D S 形曲线嵌入 2D
t = np.linspace(-2, 2, 300)
manifold = np.column_stack([t, np.tanh(2*t)])
n = len(t)
sigma = 0.12
noisy = manifold + rng.normal(0, sigma, manifold.shape)

# 局部 PCA 去噪器：对每个带噪点，找邻域干净点，投影到其局部切平面
def local_denoise(points_clean, points_noisy, k=25):
    out = np.zeros_like(points_noisy)
    js = []
    for i, p in enumerate(points_noisy):
        dist = np.linalg.norm(points_clean - p, axis=1)
        idx = np.argsort(dist)[:k]
        nb = points_clean[idx]
        c = nb.mean(axis=0)
        _, _, Vt = np.linalg.svd(nb - c)
        tangent = Vt[0]                       # 1D 切方向
        out[i] = c + tangent * ((p - c) @ tangent)   # 投影到切平面
        js.append(np.outer(tangent, tangent))  # J_D ≈ Π_T
    return out, np.array(js)

denoised, J = local_denoise(manifold, noisy)

# 误差分解：法向 vs 切向
errors_before = []
errors_after = []
for i in range(n):
    idx = np.argsort(np.linalg.norm(manifold - noisy[i], axis=1))[:25]
    _, _, Vt = np.linalg.svd(manifold[idx] - manifold[idx].mean(axis=0))
    tangent = Vt[0]
    normal = np.array([-tangent[1], tangent[0]])
    e0 = noisy[i] - manifold[i]
    e1 = denoised[i] - manifold[i]
    errors_before.append([abs(e0 @ tangent), abs(e0 @ normal)])
    errors_after.append([abs(e1 @ tangent), abs(e1 @ normal)])
errors_before = np.array(errors_before); errors_after = np.array(errors_after)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
ax = axes[0]
ax.plot(manifold[:,0], manifold[:,1], 'k-', lw=2, label='流形 M')
ax.scatter(noisy[:,0], noisy[:,1], s=6, alpha=.4, color='#d62728', label='带噪观测')
ax.scatter(denoised[:,0], denoised[:,1], s=5, alpha=.5, color='#1f77b4', label='去噪后 (投影回流形)')
ax.set_title('(A) 去噪 = 沿法向投影回流形'); ax.legend(fontsize=8); ax.grid(alpha=.3)

ax = axes[1]
labels = ['去噪前', '去噪后']
tang = [errors_before[:,0].mean(), errors_after[:,0].mean()]
norm = [errors_before[:,1].mean(), errors_after[:,1].mean()]
x = np.arange(2)
ax.bar(x, tang, width=.5, label='切向残差', alpha=.85)
ax.bar(x, norm, width=.5, bottom=tang, label='法向残差', alpha=.85)
eigvals = np.linalg.eigvalsh(J.mean(axis=0))
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_ylabel('到流形的平均距离')
ax.set_title(f'(B) 法向误差被消除；$\\overline{{J_D}}$ 特征值={eigvals.round(3)}')
ax.legend(fontsize=8); ax.grid(alpha=.3, axis='y')

plt.tight_layout()
out = os.path.join(HERE, 'fig_00_02_denoising_autoencoder_geometry.png')
plt.savefig(out, dpi=120, bbox_inches='tight')
print(f'[OK] 图已保存: {out}')
print(f'去噪前平均法向残差={errors_before[:,1].mean():.4f}, 去噪后={errors_after[:,1].mean():.4f}')
print(f'J_D 平均特征值={eigvals.round(4)} (理论 {1,0})')
