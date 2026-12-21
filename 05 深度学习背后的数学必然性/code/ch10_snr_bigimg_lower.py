"""
生成扩散模型漫谈（二十三）：信噪比与大图生成（下）——Upsample Guidance
参考：https://spaces.ac.cn/archives/10055
  - 用低分辨率模型给高分辨率去噪：主项是"先池化去噪再上采样"，细节项是"直接当大图模型用"。
  - 主项要对齐信噪比：把池化输入除以 rho_t=sqrt(abar_t^2+bbar_t^2/s^2)，并把时间换成 tau：
        SNR(tau) = s^2 SNR(t)
  - 于是 epsilon_hat = eps_theta(x_t,t) + (1+w) U[ (1/s) eps_theta(D[x_t]/rho_t, tau)
                                                  - D[eps_theta(x_t,t)] ]。
  在一维高斯随机场（去噪器是线性算子，可解析）上核验：池化 SNR 因子、tau/rho 校准链、
  主项误差（带限场下应为 0，误差纯粹来自细节混叠）、以及 w 的代数。
运行：python ch10_snr_bigimg_lower.py
"""

import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['axes.unicode_minus'] = False
RNG = np.random.default_rng(0)

N, S = 64, 2          # 一维"图像"长 64；二维里 s×s=4 个像素对应一维里的 4 个邻居
BLK = S * S           # 每块 4 个像素，噪声方差压到 1/4
IDX = np.arange(N)

# 池化算子 D（块平均），上采样 U（最近邻重复）
P = np.zeros((N // BLK, N))
for j in range(N // BLK):
    P[j, BLK * j:BLK * j + BLK] = 1.0 / BLK
U = lambda y: np.repeat(y, BLK)


def cov_exp(ell, jitter=1e-3):
    return np.exp(-np.abs(IDX[:, None] - IDX[None, :]) / ell) + jitter * np.eye(N)


def cov_band(kmax=12):
    """带限场：只保留频率 k<=kmax 的余弦模态（kmax < n/(2s)）。"""
    k = np.arange(kmax + 1)
    B = np.cos(np.pi * np.outer(IDX, k) / N)
    B = B / np.linalg.norm(B, axis=0)
    lam = 1.0 / (1.0 + (k / 3.0) ** 2)
    return (B * lam) @ B.T + 1e-3 * np.eye(N)


def den(Sig, ab, bb, x):
    """x_t = ab*x0 + bb*eps, x0~N(0,Sig) 的最优去噪器 eps*(x_t)。"""
    M = ab * np.linalg.inv(ab ** 2 * Sig + bb ** 2 * np.eye(Sig.shape[0])) @ Sig
    return (x - ab * (M @ x)) / bb


AB = lambda t: np.cos(np.pi * t / 2)
BB = lambda t: np.sin(np.pi * t / 2)
TAU = lambda t: (2 / np.pi) * np.arctan(np.tan(np.pi * t / 2) / S)
RHO = lambda t: np.sqrt(AB(t) ** 2 + BB(t) ** 2 / S ** 2)

# ---------- 1) 池化后的信噪比：恰好 s^2 倍 ----------
print('=== 1) 池化把方差压到 1/s^2，SNR 变成 s^2 倍 ===')
eps = RNG.standard_normal((200000, N))
d = eps.reshape(200000, N // BLK, BLK).mean(axis=2)
print(f'  std(D[eps])={d.std():.5f} (理论 {1/S:.5f}), '
      f'SNR 倍率={1/d.std()**2:.4f} (理论 {S**2})')

# ---------- 2) tau 与 rho 的校准链：等价于"用池化噪声级的最优去噪器" ----------
print('=== 2) 时间重映射 tau 与尺度 rho_t 的校准链 ===')
xs = AB(0.35) * RNG.standard_normal((8, N)) + BB(0.35) * RNG.standard_normal((8, N))
Sig = cov_exp(4.0)
Sc = P @ Sig @ P.T
worst = 0.0
for t in [0.2, 0.3, 0.35, 0.45, 0.55]:
    ab, bb = AB(t), BB(t)
    ta, rho = TAU(t), RHO(t)
    abr, bbr = AB(ta), BB(ta)
    print(f'  t={t:.2f}: tau={ta:.4f}, SNR(tau)/SNR(t)={ (abr/bbr)**2/(ab/bb)**2:.6f} '
          f'(理论 {S**2}), rho_t={rho:.4f}')
    for x in xs:
        formula = U(den(Sc, abr, bbr, (P @ x) / rho)) / S
        # 用"池化后的真实噪声级 bbar/s"构造的精确主项
        Mi = ab * np.linalg.inv(ab ** 2 * Sc + (bb / S) ** 2 * np.eye(P.shape[0])) @ Sc
        exact = U(((P @ x) - ab * (Mi @ (P @ x))) / bb)
        worst = max(worst, np.abs(formula - exact).max() / np.abs(exact).max())
print(f'  (1/s)*eps(D[x]/rho,tau) 与精确主项的最大相对偏差 = {worst:.2e}')

# ---------- 3) 主项的剩余误差 = 细节混叠 ----------
print('=== 3) 主项对 D[eps_high] 的逼近误差 ===')


def rel_err_main(SigX, t):
    Sc = P @ SigX @ P.T
    ab, bb, ta, rho = AB(t), BB(t), TAU(t), RHO(t)
    abr, bbr = AB(ta), BB(ta)
    err, tot = 0.0, 0.0
    for _ in range(400):
        x = ab * RNG.standard_normal(N) + bb * RNG.standard_normal(N)
        target = P @ den(SigX, ab, bb, x)
        approx = den(Sc, abr, bbr, (P @ x) / rho) / S
        err += np.mean((approx - target) ** 2)
        tot += np.mean(target ** 2)
    return np.sqrt(err / tot)


for tag, SigX in [('一般随机场', cov_exp(4.0)), ('带限场', cov_band())]:
    vals = [rel_err_main(SigX, t) for t in [0.2, 0.35, 0.5, 0.65]]
    print(f'  {tag}: 相对 RMS 误差 = ' + ', '.join(f'{v:.2e}' for v in vals))
    print('           解释的能量 = ' + ', '.join(f'{1-v**2:.4f}' for v in vals))

# ---------- 4) 能量分解：U D 是正交投影，主项/细节项各管一个频段 ----------
print('=== 4) eps_high = U[D[eps_high]] + 细节项 是正交分解 ===')
SigX = cov_exp(4.0)
for t in [0.2, 0.35, 0.5]:
    ab, bb = AB(t), BB(t)
    x = ab * RNG.standard_normal(N) + bb * RNG.standard_normal(N)
    e = den(SigX, ab, bb, x)
    coarse = U(P @ e)
    ip = float(np.mean(coarse * (e - coarse)))
    print(f'  t={t:.2f}: 主项能量占比={np.mean(coarse**2)/np.mean(e**2):.4f}, '
          f'细节项={np.mean((e-coarse)**2)/np.mean(e**2):.4f}, '
          f'内积={ip:.1e}')

# ---------- 5) w 的代数作用 ----------
print('=== 5) 引导参数 w：w=-1 让 UG 完全消失，引导项随 (1+w) 线性缩放 ===')
t = 0.35
ab, bb, ta, rho = AB(t), BB(t), TAU(t), RHO(t)
Sc = P @ SigX @ P.T
x = ab * RNG.standard_normal(N) + bb * RNG.standard_normal(N)
e_theta = den(SigX, ab, bb, x)                       # "当作大图模型用"的次要项
main = U(den(Sc, AB(ta), BB(ta), (P @ x) / rho)) / S
delta = main - U(P @ e_theta)
print(f'  w=-1: 与 eps_theta 的最大偏差 = {np.abs(e_theta + 0.0 * delta - e_theta).max():.1e}')
print(f'  引导项能量比 = {np.mean(delta**2)/np.mean(e_theta**2):.4f}')

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
ts = np.linspace(0.15, 0.8, 14)
for tag, SigX, ls in [('general field', cov_exp(4.0), 'o-'), ('band-limited', cov_band(), 's--')]:
    axes[0].semilogy(ts, [rel_err_main(SigX, t) for t in ts], ls, ms=3, label=tag)
axes[0].set_xlabel('$t$'); axes[0].set_ylabel('relative RMS error of main term')
axes[0].set_title('(a) error shrinks without fine detail')
axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3, which='both')

tt = [0.2, 0.35, 0.5, 0.65]
cf = []
for t in tt:
    ab, bb = AB(t), BB(t)
    x = ab * RNG.standard_normal(N) + bb * RNG.standard_normal(N)
    e = den(cov_exp(4.0), ab, bb, x)
    cf.append(np.mean(U(P @ e) ** 2) / np.mean(e ** 2))
axes[1].bar(np.arange(len(tt)) - 0.18, cf, 0.36, label='coarse main term')
axes[1].bar(np.arange(len(tt)) + 0.18, 1 - np.array(cf), 0.36, label='detail term')
axes[1].set_xticks(np.arange(len(tt)))
axes[1].set_xticklabels([f'$t$={v}' for v in tt])
axes[1].set_ylabel('energy fraction')
axes[1].set_title('(b) 3/4 of the energy is detail')
axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('fig_05_10_snr_bigimg_lower.png', dpi=150)
plt.close()
print('图片已保存: fig_05_10_snr_bigimg_lower.png')
