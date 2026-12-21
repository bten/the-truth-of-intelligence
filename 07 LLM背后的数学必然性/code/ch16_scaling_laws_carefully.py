# -*- coding: utf-8 -*-
"""16.14 前沿进展：把 Scaling Law 读仔细——算力最优分配、据数受限与拟合脆弱性

来源：Lilian Weng, "Scaling Laws, Carefully", Lil'Log, 2026-06-24
      https://lilianweng.github.io/posts/2026-06-24-scaling-laws/

核心命题：
  Chinchilla 型缩放律 L(N,D)=E+A/N^α+B/D^β 在 C≈6ND 约束下，
  最优参数与数据量都按 C 的幂律增长，指数由 α,β 唯一决定；
  当数据受限（重复 epoch）时，有效 token 数指数折扣，最优分配随之迁移。

本脚本数值核验：
  1. 闭式解：N_opt ∝ C^{β/(α+β)}, D_opt ∝ C^{α/(α+β)}；
  2. 用 Besiroglu 复现值 α=0.3478, β=0.3658 得 N_opt∝C^{0.5126}；
     对照 Kaplan 早期 N∝C^{0.73} 与 Chinchilla N∝C^{0.50} 的分歧；
  3. 固定 C 下损失对 N 呈 U 形，最优点与闭式解一致；
  4. 重复数据有效 token：D'=U_D(1+r_D(1-exp(-R_D/r_D)))，随 epoch 边际递减。
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os


def get_chinese_font():
    for name in ['SimHei', 'Microsoft YaHei', 'SimSun']:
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
OUT = os.path.dirname(os.path.abspath(__file__))

# Chinchilla 复现值（Besiroglu et al. 2024 对 Hoffmann 数据的重拟合）
A, B, E = 482.01, 2085.43, 1.8172
alpha, beta = 0.3478, 0.3658


def loss(N, D):
    return E + A / N ** alpha + B / D ** beta


def loss_at_C(N, C):
    D = C / (6.0 * N)
    return loss(N, D)


# --- 1) 最优分配指数 ---
pN = beta / (alpha + beta)
pD = alpha / (alpha + beta)
print(f"N_opt ∝ C^{pN:.4f},  D_opt ∝ C^{pD:.4f}  (α+β={alpha+beta:.4f})")
print(f"Kaplan 早期 N∝C^0.73 / Chinchilla N∝C^0.50 / 本拟合 N∝C^{pN:.4f}")

# --- 2) 固定 C 的 U 形扫描 ---
C = 1e24
Ns = np.logspace(7, 12, 400)
Ls = loss_at_C(Ns, C)
N_best = Ns[np.argmin(Ls)]
# 闭式解
N_closed = (alpha * A / (beta * B)) ** (1 / (alpha + beta)) * (C / 6) ** pN
D_best = C / (6 * N_best)
print(f"C=1e24: 扫描最优 N={N_best:.2e}, 闭式 N={N_closed:.2e}, 相对差 {abs(N_best-N_closed)/N_closed:.3%}")
print(f"对应 D={D_best:.2e}, 损失={Ls.min():.4f}")

# --- 3) 重复数据有效 token 折扣 ---
# Muennighoff et al. 2023 形式：D' = U_D + U_D*r_D*(1-exp(-R_D/r_D))
U_D = 1e10
r_D = 15.0
R_D = np.linspace(0, 100, 200)
D_eff = U_D + U_D * r_D * (1 - np.exp(-R_D / r_D))
# 边际收益：每增加一次 epoch 带来的有效 token 增量
dD_dR = np.gradient(D_eff, R_D)
print(f"R_D=0->100: 有效token {D_eff[0]:.2e} -> {D_eff[-1]:.2e} (饱和上限 {U_D*(1+r_D):.2e})")
print(f"边际增量 R_D=0.5: {dD_dR[1]:.2e}, R_D=50: {dD_dR[100]:.2e} (比值 {dD_dR[1]/dD_dR[100]:.1f}x)")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

ax[0].loglog(Ns, Ls, lw=2)
ax[0].axvline(N_best, color='r', ls='--', label=f'最优 N≈{N_best:.1e}')
ax[0].set_xlabel('参数量 N'); ax[0].set_ylabel('测试损失 L')
ax[0].set_title(f'C=1e24 下损失对 N 呈 U 形\nN_opt∝C^{pN:.3f}')
ax[0].legend(fontsize=9); ax[0].grid(alpha=0.3)

Cs = np.logspace(20, 26, 30)
ax[1].loglog(Cs, (Cs / 6) ** pN, label=f'N_opt∝C^{pN:.3f}')
ax[1].loglog(Cs, (Cs / 6) ** 0.73, ls='--', label='Kaplan 早期 ∝C^0.73')
ax[1].loglog(Cs, (Cs / 6) ** 0.50, ls=':', label='Chinchilla ∝C^0.50')
ax[1].set_xlabel('算力 C'); ax[1].set_ylabel('最优参数量 N_opt')
ax[1].set_title('最优分配指数：三个拟合的分歧')
ax[1].legend(fontsize=9); ax[1].grid(alpha=0.3)

ax[2].plot(R_D, D_eff / U_D, lw=2, color='g')
ax[2].axhline(1 + r_D, color='gray', ls=':', label=f'饱和上限 1+r_D={1+r_D:.0f}')
ax[2].set_xlabel('重复 epoch 数 R_D'); ax[2].set_ylabel("有效 token / U_D")
ax[2].set_title('重复数据的指数折扣：边际递减')
ax[2].legend(fontsize=9); ax[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig_07_16_scaling_laws_carefully.png'), dpi=150)
plt.close()
print('saved fig_07_16_scaling_laws_carefully.png')
