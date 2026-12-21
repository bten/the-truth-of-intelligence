"""
重新思考学习率与 Batch Size：平均场、EMA 与 Muon
参考：苏剑林《重新思考学习率与Batch Size（一）：现状》
      https://spaces.ac.cn/archives/11260
      （二）平均场  https://spaces.ac.cn/archives/11280
      （三）Muon    https://spaces.ac.cn/archives/11285
      （四）EMA     https://spaces.ac.cn/archives/11301

核心结论：
  1) 平均场一行近似（把求平均移进函数）：
         E[sign(g~_B)] ≈ E[g~_B]/sqrt(E[g~_B^2])
                       = sign(g)/sqrt(1 + B_simple/B),
       其中 B_simple = tr(Sigma)/||g||^2。
  2) 最优学习率（二阶展开）：
         eta* ≈ E[phi_B]^T g / tr(E[phi_B phi_B^T] H).
     SignSGD / Muon 在各自假设下都化为 eta* ≈ eta_max / sqrt(1+B_simple/B)。
  3) 动量（EMA）的作用等价于把 Batch Size 放大 (1+beta1)/(1-beta1) 倍。
  4) 数据效率：(S/S_min - 1)(E/E_min - 1) = 1，与优化器无关。

运行：python ch06_meanfield_lr_batch.py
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

RNG = np.random.default_rng(42)

# ---------------- 1) 平均场：E[sign(g~_B)] ----------------
g_scalar, sigma = 1.0, 2.0
B_list = np.array([1, 2, 5, 10, 20, 50, 100, 200, 500])
mc, theory = [], []
for B in B_list:
    samples = g_scalar + sigma * RNG.standard_normal(200000) / np.sqrt(B)
    mc.append(np.mean(np.sign(samples)))
    B_simple = sigma ** 2 / g_scalar ** 2
    theory.append(g_scalar / np.sqrt(g_scalar ** 2 + sigma ** 2 / B))
mc, theory = np.array(mc), np.array(theory)
print('=== E[sign(g~_B)] 的平均场近似 ===')
for B, a, b in zip(B_list, mc, theory):
    print(f'B={B:>4d}  实测 {a:.4f}  理论 {b:.4f}')
print(f'最大绝对误差 {np.max(np.abs(mc - theory)):.4f}')

# ---------------- 2) SignSGD 最优学习率 vs B ----------------
d = 40
g = RNG.standard_normal(d)
sigma_vec = 0.5 * np.ones(d)
H = np.diag(np.abs(RNG.standard_normal(d)) + 0.5)  # 对角 Hessian
eta_max = np.sum(np.abs(g)) / np.trace(H)  # SignSGD 在对角 Hessian 下的 eta_max
B_simple = np.sum(sigma_vec ** 2) / (g @ g)

eta_mc, eta_th = [], []
for B in B_list:
    # 用大量样本估计 E[phi], E[phi phi^T]
    n_sample = 200000
    noise = RNG.standard_normal((n_sample, d)) * sigma_vec / np.sqrt(B)
    phi = np.sign(g + noise)
    Ephi = phi.mean(axis=0)
    Epp = phi.T @ phi / n_sample
    eta_hat = (Ephi @ g) / np.trace(Epp @ H)
    eta_mc.append(eta_hat)
    eta_th.append(eta_max / np.sqrt(1 + B_simple / B))
eta_mc, eta_th = np.array(eta_mc), np.array(eta_th)
print('\n=== SignSGD 最优学习率 ===')
print(f'eta_max={eta_max:.4f}, B_simple={B_simple:.4f}')
for B, a, b in zip(B_list, eta_mc, eta_th):
    print(f'B={B:>4d}  蒙特卡洛 {a:.4f}  理论 {b:.4f}')
print(f'相对误差 {np.max(np.abs(eta_mc - eta_th) / eta_th):.2%}')

# ---------------- 3) 动量 = 放大 Batch ----------------
beta1 = 0.9
B0 = 4
# 模拟 SGDM 的 E[sign(m_t)]：m_t 是带噪声梯度的 EMA
n_sample, T = 100000, 400
m = np.zeros((n_sample, d))
phi_sum = np.zeros(d)
for t in range(1, T + 1):
    noise = RNG.standard_normal((n_sample, d)) * sigma_vec / np.sqrt(B0)
    m = beta1 * m + (1 - beta1) * (g + noise)
    if t > 300:  # 近稳态
        phi_sum += np.sign(m).sum(axis=0)
phi_ema = phi_sum / (n_sample * 100)
B_eff = B0 * (1 + beta1) / (1 - beta1)
theory_ema = g / np.sqrt(g ** 2 + sigma_vec ** 2 / B_eff)
print('\n=== 动量 = 放大 Batch ===')
print(f'物理 Batch {B0}，动量 beta1={beta1}，等效 Batch = {B_eff:.2f}')
print(f'E[sign(m)] 模拟 {phi_ema[:4]}')
print(f'平均场理论   {theory_ema[:4]}')
print(f'最大绝对误差 {np.max(np.abs(phi_ema - theory_ema)):.4f}')

# ---------------- 4) Muon 最优学习率 vs B ----------------
n, mm = 24, 12
G = RNG.standard_normal((n, mm)) / np.sqrt(mm)
G_sigma = 0.5
def msign(X):
    U, s, Vh = np.linalg.svd(X, full_matrices=False)
    return U @ np.diag(np.sign(s)) @ Vh

eta_muon_mc, eta_muon_th = [], []
B_simple_muon = mm * n * G_sigma ** 2 / np.sum(G ** 2)
# Muon 的特殊 Hessian 假设：H[X] = X (G^T G)^{1/2}
Q = np.linalg.cholesky(G.T @ G)  # (G^T G)^{1/2} 的一个对称平方根
eta_max_muon = 1.0  # 该假设下 eta* 的上界，取 1 作标度
for B in B_list:
    noise = RNG.standard_normal((5000, n, mm)) * G_sigma / np.sqrt(B)
    Phi = np.array([msign(G + x) for x in noise])
    Ephi = Phi.mean(axis=0)
    Epp = np.einsum('bij,bik->jk', Phi, Phi) / len(Phi)
    denom = np.trace(Epp @ Q)  # tr(E[phi phi^T] H) = tr(E[phi phi^T] Q)
    eta_hat = (Ephi * G).sum() / denom
    eta_muon_mc.append(eta_hat)
    eta_muon_th.append(eta_max_muon / np.sqrt(1 + B_simple_muon / B))
eta_muon_mc, eta_muon_th = np.array(eta_muon_mc), np.array(eta_muon_th)
print('\n=== Muon 最优学习率 ===')
print(f'B_simple={B_simple_muon:.4f}')
for B, a, b in zip(B_list, eta_muon_mc, eta_muon_th):
    print(f'B={B:>4d}  蒙特卡洛 {a:.4f}  理论 {b:.4f}')

# ---------------- 5) 数据效率曲线 ----------------
S_ratio = np.linspace(1.001, 6, 200)
E_ratio = 1 + 1 / (S_ratio - 1)

fig, axes = plt.subplots(2, 2, figsize=(12, 8.4))

ax = axes[0, 0]
ax.semilogx(B_list, mc, 'o', label='蒙特卡洛')
ax.semilogx(B_list, theory, '-', label=r'$g/\sqrt{g^2+\sigma^2/B}$')
ax.set_xlabel('Batch Size B')
ax.set_ylabel(r'$\mathbb{E}[\mathrm{sign}(\tilde g_B)]$')
ax.set_title('平均场：一行替代 erf 推导')
ax.legend()
ax.grid(alpha=0.3)

ax = axes[0, 1]
ax.semilogx(B_list, eta_mc, 'o', label='蒙特卡洛')
ax.semilogx(B_list, eta_th, '-', label=r'$\eta_{\max}/\sqrt{1+B_{\rm simple}/B}$')
ax.set_xlabel('Batch Size B')
ax.set_ylabel(r'最优学习率 $\eta^*$')
ax.set_title('SignSGD：最优学习率随 B 的缩放')
ax.legend()
ax.grid(alpha=0.3)

ax = axes[1, 0]
ax.semilogx(B_list, eta_muon_mc, 'o', label='蒙特卡洛（msign）')
ax.semilogx(B_list, eta_muon_th, '-', label='与 SignSGD 同形式')
ax.set_xlabel('Batch Size B')
ax.set_ylabel(r'最优学习率 $\eta^*$')
ax.set_title('Muon：换坐标系加 sign，规律不变')
ax.legend()
ax.grid(alpha=0.3)

ax = axes[1, 1]
ax.plot(S_ratio, E_ratio, lw=2)
ax.set_xlabel(r'$S/S_{\min}$')
ax.set_ylabel(r'$E/E_{\min}$')
ax.set_title(r'数据效率：$(S/S_{\min}-1)(E/E_{\min}-1)=1$')
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('fig_05_06_meanfield_lr_batch.png', dpi=150)
print('\n图已保存：fig_05_06_meanfield_lr_batch.png')
