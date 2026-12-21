"""
MuP之上：1. 好模型的三个特征
参考：苏剑林《MuP之上：1. 好模型的三个特征》
      https://spaces.ac.cn/archives/11340

三个条件（f: R^din -> R^dout，RMS 范数 ||x||_RMS = ||x||_2/sqrt(d)）：
  前向稳定性: max_x ||f(x;w)||_RMS = Theta(1)
  依赖稳定性: max_{x1,x2} ||f(x1)-f(x2)||_RMS / ||x1-x2||_RMS = Theta(1)
  更新稳定性: max_x ||f(x;w+dw)-f(x;w)||_RMS = Theta(1)

本脚本在线性层 + RMSNorm 上验证：
  - 权重按 1/sqrt(d) 缩放时，前向/依赖/更新三项都随宽度保持 Theta(1)；
  - 不缩放时前向与依赖都随 sqrt(d) 增长；
  - 更新量用 msign / sign（Frobenius 尺度 sqrt(d)）时更新稳定性 Theta(1)，
    用 Frobenius 归一化（尺度 1）时输出变化随 1/sqrt(d) 衰减。

运行：python ch06_three_conditions_good_model.py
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

RNG = np.random.default_rng(0)
WIDTHS = [64, 128, 256, 512, 1024]
BATCH = 20000


def rms(x):
    return np.sqrt(np.mean(x ** 2, axis=-1))


def msign(M):
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    return U @ Vt


def run(d):
    x = RNG.normal(size=(BATCH, d))
    x = x / rms(x)[:, None]                    # 输入 RMSNorm
    W_s = RNG.normal(size=(d, d)) / np.sqrt(d)  # 缩放权重
    W_u = RNG.normal(size=(d, d))               # 未缩放权重

    def f(xx, W):
        return xx @ W

    fwd_s = np.max(rms(f(x, W_s)))
    fwd_u = np.max(rms(f(x, W_u)))
    dep_s = np.max(rms(f(x[:BATCH // 2], W_s) - f(x[BATCH // 2:], W_s))
                    / rms(x[:BATCH // 2] - x[BATCH // 2:]))
    dep_u = np.max(rms(f(x[:BATCH // 2], W_u) - f(x[BATCH // 2:], W_u))
                    / rms(x[:BATCH // 2] - x[BATCH // 2:]))

    M = RNG.normal(size=(d, d))
    delta = 0.01
    upd_muon = np.max(rms(f(x, W_s + delta * msign(M)) - f(x, W_s)))
    upd_sign = np.max(rms(f(x, W_s + delta * np.sign(M)) - f(x, W_s)))
    U = M / np.linalg.norm(M)                  # Frobenius 归一化，尺度 1
    upd_frob = np.max(rms(f(x, W_s + delta * U) - f(x, W_s)))

    # 雅可比界：ratio <= sqrt(din*dout)*||J||_2
    J = W_s
    spec = np.linalg.svd(J, compute_uv=False)[0]
    bound = np.sqrt(d * d) * spec / np.sqrt(d)  # 换算到 RMS 比值
    return fwd_s, fwd_u, dep_s, dep_u, upd_muon, upd_sign, upd_frob, dep_s, bound


rows = [run(d) for d in WIDTHS]
fwd_s = [r[0] for r in rows]
fwd_u = [r[1] for r in rows]
dep_s = [r[2] for r in rows]
dep_u = [r[3] for r in rows]
upd_muon = [r[4] for r in rows]
upd_sign = [r[5] for r in rows]
upd_frob = [r[6] for r in rows]

print('=== 宽度 vs 三个条件 ===')
print('  d     前向(scaled)  前向(raw)  依赖(scaled)  依赖(raw)  更新(msign)  更新(sign)  更新(frob)')
for i, d in enumerate(WIDTHS):
    print(f'  {d:5d}  {fwd_s[i]:11.3f}  {fwd_u[i]:9.3f}  {dep_s[i]:11.3f}  {dep_u[i]:9.3f}'
          f'  {upd_muon[i]:10.4f}  {upd_sign[i]:10.4f}  {upd_frob[i]:9.4f}')

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].loglog(WIDTHS, fwd_s, 'o-', label=r'$W\sim1/\sqrt{d}$')
axes[0].loglog(WIDTHS, fwd_u, 's--', label=r'$W\sim N(0,1)$')
axes[0].loglog(WIDTHS, dep_s, '^-', label='依赖稳定性 (scaled)')
axes[0].loglog(WIDTHS, dep_u, 'v--', label='依赖稳定性 (raw)')
axes[0].set_xlabel('宽度 $d$')
axes[0].set_ylabel('量级')
axes[0].set_title('(a) 前向与依赖稳定性')
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3, which='both')

axes[1].loglog(WIDTHS, upd_muon, 'o-', label='msign 更新')
axes[1].loglog(WIDTHS, upd_sign, 's--', label='sign 更新')
axes[1].loglog(WIDTHS, upd_frob, '^-.', label='Frobenius 归一化')
axes[1].set_xlabel('宽度 $d$')
axes[1].set_ylabel('输出变化 RMS')
axes[1].set_title('(b) 更新稳定性')
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3, which='both')

plt.tight_layout()
plt.savefig('fig_05_06_three_conditions.png', dpi=150)
plt.close()
print('图片已保存: fig_05_06_three_conditions.png')
