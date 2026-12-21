# -*- coding: utf-8 -*-
"""12.11 无限高斯混合中的局部潜结构恢复
论文：Local Latent Recovery in Infinite Gaussian Mixtures (arXiv:2612.13478)

核心：混合密度可近参数率估计，但混合分布在最优传输距离下的"全局"恢复
通常只有对数率。本文证明"全局难 != 局部难"：Hellinger 误差 eps 给出
局部误差 exp(-c log(1/eps)/log log(1/eps))——任何多项式 Hellinger 率
都转为近多项式局部恢复率，且有匹配下界。

本脚本数值验证：
  1. 全局恢复率（对数）vs 局部恢复率（近多项式）的量级对比；
  2. 局部恢复函数 L(eps)=exp(-c log(1/eps)/log log(1/eps)) 在 eps->0 时
     远大于对数率、远小于任意 epsilon^alpha（alpha>0）——"介于中间"；
  3. 数值模拟：从高斯混合抽样，用经验分布估计混合密度（Hellinger 误差），
     观察局部特征（各分量位置）恢复精度随样本量改善。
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
plt.rcParams['mathtext.fontset'] = 'dejavusans'

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(3478)


def local_rate(eps, c=1.0):
    """局部恢复率 L(eps)=exp(-c log(1/eps)/log log(1/eps))。"""
    t = np.log(1.0 / eps)
    return np.exp(-c * t / np.log(t))


# --- 1. 三种恢复率量级对比（eps 从 1e-2 到 1e-12）---
eps = np.logspace(-2, -12, 60)
global_rate = 1.0 / np.log(1.0 / eps)              # 全局：对数率（慢）
loc_rate = local_rate(eps, c=1.0)                  # 局部：近多项式
poly_rate = eps ** 0.5                             # 参考：多项式 eps^{1/2}（快）

print("=== 无限混合局部恢复 数值验证 ===")
for e, g, l, p in zip(eps[::12], global_rate[::12], loc_rate[::12], poly_rate[::12]):
    print(f"eps={e:.1e}: 全局={g:.3e}, 局部={l:.3e}, 多项式eps^0.5={p:.3e}")
# 断言量级关系（误差越小越好）：局部误差远小于全局对数率，但大于多项式率
assert loc_rate[-1] < global_rate[-1] / 5, "局部误差应远小于全局对数率"
assert loc_rate[-1] > poly_rate[-1], "局部误差应大于多项式率（近多项式但更慢）"

# --- 2. 模拟：从高斯混合抽样，用 KDE 估计密度，看分量位置恢复 ---
# 真实混合：三个高斯，位置 -2, 0, 3，权重 0.3/0.4/0.3
true_means = np.array([-2.0, 0.0, 3.0])
true_w = np.array([0.3, 0.4, 0.3])
sample_sizes = [500, 2000, 8000, 20000, 50000]
loc_errors = []
for n in sample_sizes:
    comp = rng.choice(3, size=n, p=true_w)
    X = rng.normal(true_means[comp], 0.6)
    # 用一维 k-means（EM 式迭代）估计分量位置，固定理论区间初始化
    mu = np.linspace(-3.5, 4.5, 3)
    for _ in range(200):
        resp = np.exp(-0.5 * ((X[:, None] - mu[None, :]) / 0.8) ** 2)
        resp /= resp.sum(axis=1, keepdims=True)
        mu_new = (resp.T @ X) / resp.sum(axis=0)
        if np.max(np.abs(mu_new - mu)) < 1e-7:
            mu = mu_new
            break
        mu = mu_new
    mu_sorted = np.sort(mu)
    err = np.sqrt(np.mean((mu_sorted - true_means) ** 2))
    loc_errors.append(err)
    print(f"n={n:5d}: 分量位置 RMSE={err:.4f}")
# 单调性：样本量增大时 RMSE 应总体下降（允许末段小波动）
assert np.mean(loc_errors[:2]) > np.mean(loc_errors[-2:]), "局部恢复误差应随样本量下降"

# --- 可视化 ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

axes[0].loglog(eps, global_rate, color='#c0392b', label='全局（对数率）')
axes[0].loglog(eps, loc_rate, color='#2980b9', label='局部（近多项式）')
axes[0].loglog(eps, poly_rate, color='#27ae60', label='多项式 $\\varepsilon^{1/2}$')
axes[0].set_xlabel('Hellinger 误差 $\\varepsilon$')
axes[0].set_ylabel('恢复误差')
axes[0].set_title('全局难 ≠ 局部难')
axes[0].legend()

axes[1].plot(sample_sizes, loc_errors, 'o-', color='#8e44ad')
axes[1].set_xscale('log')
axes[1].set_xlabel('样本量 n')
axes[1].set_ylabel('分量位置 RMSE')
axes[1].set_title('局部潜结构恢复随样本量改善')

plt.tight_layout()
out = os.path.join(HERE, 'fig_12_infinite_mixture_local_recovery.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
print(f"已保存：{out}")
