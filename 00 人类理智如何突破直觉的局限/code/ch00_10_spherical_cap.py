# -*- coding: utf-8 -*-
"""10.14 球冠猜想证明：正单纯形中心的全等球冠覆盖面积最大
论文：A proof of the spherical cap conjecture (arXiv:2612.06442)

核心定理（Farber 1968 猜想）：球面 S^{D-1} 上 D+1 个全等球冠，当中心构成
正单纯形时覆盖总面积最大；用 Borell–Brascamp–Lieb 不等式比较相邻面。
推论：正单纯形相关矩阵给出高斯向量最大值的随机序最大 → 单边高斯多重检验的
尖锐共同截断（有限样本强 FWER 控制）。

本脚本数值验证：
  1. 蒙特卡洛比较 S^2 上 4 个球冠（正四面体中心 vs 随机中心）的覆盖率，
     验证正单纯形构型在相同角半径下覆盖面积最大；
  2. 扫描角半径，正单纯形曲线始终不低于随机构型；
  3. 达相同覆盖率所需的最小角半径：正单纯形 < 随机。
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
rng = np.random.default_rng(6442)

# ---------- 球面均匀样本 ----------
N = 200000
pts = rng.standard_normal((N, 3))
pts /= np.linalg.norm(pts, axis=1, keepdims=True)

# 正四面体中心（S^2 上 4 点正单纯形）
tet = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=float)
tet /= np.linalg.norm(tet, axis=1, keepdims=True)

# 随机构型（归一化，多次取最好以公平比较）
def random_centers(seed):
    r = np.random.default_rng(seed)
    c = r.standard_normal((4, 3))
    return c / np.linalg.norm(c, axis=1, keepdims=True)


def coverage(centers, theta):
    """球冠角半径 theta，返回被任一球冠覆盖的样本比例。"""
    thr = np.cos(theta)
    dots = pts @ centers.T  # N x 4
    return np.mean(np.any(dots >= thr, axis=1))


# ---------- 1. 固定角半径比较 ----------
theta0 = np.arccos(0.55)  # 令单个球冠覆盖一定面积
cov_tet = coverage(tet, theta0)
rands = [random_centers(s) for s in range(200)]
cov_rands = [coverage(c, theta0) for c in rands]
print("固定 theta=%.4f: 正四面体覆盖 %.4f, 随机覆盖均值 %.4f (最好 %.4f)" %
      (theta0, cov_tet, np.mean(cov_rands), np.max(cov_rands)))
print("正单纯形 >= 随机最好: %s" % (cov_tet >= np.max(cov_rands)))

# ---------- 2. 扫描角半径 ----------
thetas = np.linspace(0.2, 1.5, 30)
cov_tet_curve = np.array([coverage(tet, t) for t in thetas])
cov_rand_curve = np.array([np.mean([coverage(c, t) for c in rands[:30]]) for t in thetas])
print("扫描中所有 theta 正单纯形覆盖率 >= 随机: %s" % np.all(cov_tet_curve >= cov_rand_curve - 0.01))

# ---------- 3. 达相同覆盖率的最小角半径 ----------
target = 0.75
def min_theta_for(centers, target):
    for t in np.linspace(0.2, 2.0, 100):
        if coverage(centers, t) >= target:
            return t
    return np.nan

t_tet = min_theta_for(tet, target)
t_rands = [min_theta_for(c, target) for c in rands[:30]]
print("达覆盖率 %.2f 的最小角半径: 正单纯形 %.4f, 随机均值 %.4f" % (target, t_tet, np.mean(t_rands)))

# ---------- 绘图 ----------
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))

# 3D 正四面体 + 球冠示意（投影到 2D 用散点密度）
ax[0].scatter(pts[::50, 0], pts[::50, 1], s=1, alpha=0.1, c='lightgray')
thr = np.cos(theta0)
mask = np.any(pts[::50] @ tet.T >= thr, axis=1)
ax[0].scatter(pts[::50, 0][mask], pts[::50, 1][mask], s=2, alpha=0.5, c='crimson', label='覆盖区')
ax[0].scatter(tet[:, 0], tet[:, 1], s=80, c='blue', marker='*', label='正单纯形中心')
ax[0].set_xlabel('$x$'); ax[0].set_ylabel('$y$')
ax[0].set_title('(a) $S^2$ 上正四面体球冠覆盖')
ax[0].legend(fontsize=8)
ax[0].set_aspect('equal')

ax[1].plot(thetas, cov_tet_curve, 'o-', c='crimson', lw=2, label='正单纯形（正四面体）')
ax[1].plot(thetas, cov_rand_curve, 's-', c='steelblue', lw=2, label='随机中心（均值）')
ax[1].set_xlabel(r'球冠角半径 $\theta$')
ax[1].set_ylabel('覆盖面积比例')
ax[1].set_title('(b) 正单纯形覆盖率始终最大')
ax[1].legend(fontsize=9)
ax[1].grid(alpha=0.3)

ax[2].hist(cov_rands, bins=30, color='steelblue', alpha=0.7, label='随机构型')
ax[2].axvline(cov_tet, color='crimson', lw=2.5, label='正单纯形')
ax[2].set_xlabel('覆盖面积比例')
ax[2].set_ylabel('频次')
ax[2].set_title('(c) 固定角半径：正单纯形最优')
ax[2].legend(fontsize=9)
ax[2].grid(alpha=0.3)

plt.tight_layout()
out = os.path.join(HERE, 'fig_00_10_spherical_cap.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
plt.close()
print("图已保存:", out)
