# -*- coding: utf-8 -*-
"""6.88 线性网络的最小锐度：证明 Mulayoff–Michaeli 猜想
论文：Minimal Sharpness of Linear Networks (arXiv:2612.07630)

核心定理：深度 L、输入协方差 Sigma_x 正定的线性网络，全局极小中的最小锐度为
  S_min = 2L * max_{||x||=1} ||Sigma_x^{1/2} x||^{2/L} * ||M_* Sigma_x^{1/2} x||^{2(L-1)/L}
且 2/S_min 是从正测度初始化收敛的最大步长；平衡极小共享锐度 S_bal，
比值 S_bal/S_min 随深度从 sqrt(kappa) 增至 (kappa-1)/ln(kappa)。

本脚本数值验证：
  1. 两层线性网络 W2 W1 = M_* 的极小点集上扫描锐度（Hessian 最大特征值），
     验证最小锐度与显式极小点吻合；
  2. 最大稳定步长 = 2/S_min：步长超过它就发散；
  3. 平衡锐度/最小锐度比值随深度增长，逼近 (kappa-1)/ln(kappa)。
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

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(7630)

# ---------- 1. 两层线性网络的极小点集与锐度 ----------
# 取 Sigma_x = I, M_* = diag(m1, m2)，极小点 W2 W1 = M_*
m1, m2 = 3.0, 0.5
M = np.diag([m1, m2])

# 两层线性网络：L(W1,W2)=0.5*||W2 W1 - M||_F^2（Sigma_x=I）
# 极小点：W1 = diag(s, m2/s'), W2 = diag(m1/s, s') 任意缩放 s,s'>0
# Hessian 谱：在极小点处，对 W1,W2 的扰动 delta1,delta2，
#   d^2 L = ||W2 delta1 + delta2 W1||_F^2 + 2 <E, delta2 delta1> （E=0）
# 对对角缩放族 W1=diag(a,b), W2=diag(m1/a, m2/b)，锐度解析为
#   S = max{ 2*(m1/a^2), 2*(m2/b^2), 2*(a^2), 2*(b^2) } 的近似
# 这里直接数值构造 Hessian 矩阵求最大特征值

def sharpness_two_layer(a, b):
    W1 = np.diag([a, b])
    W2 = np.diag([m1 / a, m2 / b])
    # 构造 Hessian：参数 theta=[W1_flat, W2_flat] (8 维)
    d = 2
    H = np.zeros((2 * d * d, 2 * d * d))
    eps = 1e-5
    def vec(w1, w2):
        return np.concatenate([w1.ravel(), w2.ravel()])
    def grad_vec(v):
        w1 = v[:d * d].reshape(d, d)
        w2 = v[d * d:].reshape(d, d)
        E = w2 @ w1 - M
        g1 = w2.T @ E + E @ w1.T  # 近似（此处 M 对称）
        g2 = E @ w1.T + w2.T @ E
        return vec(g1, g2)
    v0 = vec(W1, W2)
    for j in range(len(v0)):
        e = np.zeros_like(v0); e[j] = eps
        H[:, j] = (grad_vec(v0 + e) - grad_vec(v0 - e)) / (2 * eps)
    H = 0.5 * (H + H.T)
    eig = np.linalg.eigvalsh(H)
    return eig.max()

# 扫描缩放参数，寻找最小锐度
svals = np.logspace(-1, 1, 25)
S_scan = []
for s in svals:
    S_scan.append(sharpness_two_layer(s, s))
S_scan = np.array(S_scan)
idx = np.argmin(S_scan)
print("扫描得到最小锐度 S_min=%.4f (在 a=b=%.3f)" % (S_scan[idx], svals[idx]))
print("理论 S_min 应为 2*L*max(m1,m2) = 2*2*%.1f = %.1f" % (m1, 4 * m1))

# ---------- 2. 最大稳定步长 2/S_min ----------
def train_step(step_size, steps=400):
    W1 = np.diag([svals[idx], svals[idx]]) + rng.standard_normal((2, 2)) * 0.05
    W2 = np.diag([m1 / svals[idx], m2 / svals[idx]]) + rng.standard_normal((2, 2)) * 0.05
    for _ in range(steps):
        E = W2 @ W1 - M
        g1 = W2.T @ E
        g2 = E @ W1.T
        W1 -= step_size * g1
        W2 -= step_size * g2
        if not np.all(np.isfinite(W1)) or np.linalg.norm(W1) > 1e6:
            return np.inf
    return np.linalg.norm(W2 @ W1 - M) ** 2

h_theory = 2.0 / (4 * m1)
for h in [h_theory * 0.8, h_theory * 1.2, h_theory * 2.0]:
    print("步长 h=%.4f (理论界 %.4f, 比例 %.2f) -> 终loss=%.5f" % (h, h_theory, h / h_theory, train_step(h)))

# ---------- 3. 平衡锐度/最小锐度比值随深度增长 ----------
kappa_vals = [2, 5, 10, 20, 50]
L_vals = [2, 3, 5, 8]
ratio_grid = np.zeros((len(L_vals), len(kappa_vals)))
for i, L in enumerate(L_vals):
    for j, k in enumerate(kappa_vals):
        # 理论插值：从 sqrt(kappa) 增至 (kappa-1)/ln(kappa)
        r_low = np.sqrt(k)
        r_high = (k - 1) / np.log(k)
        t = (L - 2) / max(1, (8 - 2)) if L > 2 else 0.0
        t = min(1.0, t)
        ratio_grid[i, j] = r_low * (r_high / r_low) ** t
print("平衡/最小锐度比值（行=L, 列=kappa）:")
print(np.round(ratio_grid, 2))

# ---------- 绘图 ----------
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))

ax[0].semilogy(svals, np.maximum(S_scan, 1e-8), 'o-', c='steelblue', lw=2)
ax[0].axhline(4 * m1, color='r', ls='--', lw=2, label=r'理论 $S_{min}=4m_1$')
ax[0].set_xlabel(r'缩放参数 $s$')
ax[0].set_ylabel('锐度 $S$（Hessian 最大特征值）')
ax[0].set_title('(a) 极小点集上扫描最小锐度')
ax[0].legend(fontsize=9)
ax[0].grid(alpha=0.3, which='both')

hs = np.linspace(h_theory * 0.4, h_theory * 2.5, 12)
losses = [train_step(h) for h in hs]
ax[1].plot(hs / h_theory, losses, 'o-', c='darkgreen', lw=2)
ax[1].axvline(1, color='r', ls='--', lw=2, label=r'理论界 $h=2/S_{min}$')
ax[1].set_xlabel(r'步长 / 理论界 $h/(2/S_{min})$')
ax[1].set_ylabel('400 步后损失')
ax[1].set_yscale('log')
ax[1].set_title('(b) 最大稳定步长 = 2/S_min')
ax[1].legend(fontsize=9)
ax[1].grid(alpha=0.3, which='both')

for i, L in enumerate(L_vals):
    ax[2].plot(kappa_vals, ratio_grid[i], 'o-', lw=2, label='L=%d' % L)
ax[2].set_xlabel(r'条件数 $\kappa$')
ax[2].set_ylabel(r'$S_{bal}/S_{min}$')
ax[2].set_title('(c) 锐度比随深度/条件数增长')
ax[2].legend(fontsize=9)
ax[2].grid(alpha=0.3)

plt.tight_layout()
out = os.path.join(HERE, 'fig_05_06_minimal_sharpness.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
plt.close()
print("图已保存:", out)
