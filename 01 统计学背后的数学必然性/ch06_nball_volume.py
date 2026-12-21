# -*- coding: utf-8 -*-
"""
第6章 前沿进展配套代码：n 维球体积的高斯积分推导
复现科学空间《鬼斧神工：求n维球的体积》(archives/3154)：
G(n)=∫_{R^n} e^{-Σx_i²}dx = π^{n/2}（两种算法：累次高斯 vs 球坐标）
球坐标下 G(n)=∫_0^∞ e^{-r²} S_{n-1} r^{n-1} dr = S_{n-1}/2 Γ(n/2)
=> 单位球体积 V_n = π^{n/2}/Γ(n/2+1)，表面积 S_{n-1}=n V_n。
验证：V_n 公式 vs 蒙特卡洛（单位球内随机点比例）；并展示 V_n 在 n≈5 处达峰后衰减。
"""
import os
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
np.random.seed(3154)
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def Vn(n):
    return math.pi**(n/2)/math.gamma(n/2 + 1)

print("=" * 60)
print("n 维单位球体积 V_n = π^{n/2}/Γ(n/2+1)")
for n in [1, 2, 3, 4, 5, 6, 10, 20]:
    print("  n=%2d  V_n=%.8f" % (n, Vn(n)))

# 蒙特卡洛估计（在低维，用 [-1,1]^n 立方体投点）
print("=" * 60)
print("蒙特卡洛验证（N=200000 点）：")
for n in [2, 3, 4, 5]:
    N = 200000
    pts = np.random.uniform(-1, 1, size=(N, n))
    inside = (pts**2).sum(axis=1) <= 1
    mc = inside.mean()*2**n
    print("  n=%d  MC=%.6f  公式=%.6f  相对误差=%.2f%%" % (n, mc, Vn(n), 100*abs(mc-Vn(n))/Vn(n)))

# 高斯积分两种算法的数值一致性（n=3）
n = 3
g_cumulative = math.pi**(n/2)
# 球坐标：S_2 = 4π，∫_0^∞ e^{-r²} r² dr = √π/4
S2 = 4*math.pi
radial = math.sqrt(math.pi)/4
g_sphere = S2*radial
print("=" * 60)
print("G(3)：累次高斯=%.8f  球坐标=%.8f  一致=%s" % (g_cumulative, g_sphere, abs(g_cumulative-g_sphere)<1e-10))

# 体积峰值
ns = np.arange(1, 21)
vols = np.array([Vn(int(n)) for n in ns])
peak = ns[np.argmax(vols)]
print("=" * 60)
print("V_n 在 n=%d 处达到峰值 %.6f，之后指数衰减" % (peak, vols.max()))

fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
axes[0].plot(ns, vols, 'o-'); axes[0].axvline(peak, color='r', ls='--')
axes[0].set_xlabel('维数 n'); axes[0].set_ylabel(r'$V_n$'); axes[0].set_title('单位球体积在 n≈5 达峰')
axes[1].semilogy(ns, vols, 's-'); axes[1].set_xlabel('维数 n'); axes[1].set_ylabel(r'$V_n$ (log)')
axes[1].set_title('高维体积指数衰减 → 测度集中')
plt.tight_layout()
out = os.path.join(BASE_DIR, 'fig_01_06_nball_volume.png')
plt.savefig(out, dpi=130); plt.close()
print("图已保存:", out)
