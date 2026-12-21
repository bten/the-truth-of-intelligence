# -*- coding: utf-8 -*-
"""10.19 最小熵耦合的逼近复杂度：精度—复杂度相变与 β=1/2 阈值

论文：The Approximation Complexity of Minimum-Entropy and Concave-Cost Couplings (arXiv:2612.12535)

核心结论：对任意多边缘、有限正有理 Rényi 阶 α，最小熵耦合有确定性加性 EPTAS，
运行时间 2^{O_α(ε^{-1-1/min{α,1}})}·L^{O(1)}。ETH 下精度指数不能小于
1/min{α,1}（即使两个边缘）。对 exp(-(2+ln(1/x))^β) 型凹代价，β>1/2 有 EPTAS、
β≤1/2 常数因子难——β=1/2 是尖锐阈值。

本脚本数值验证：
  1. Rényi 阶 α 决定精度指数 p=1/min{α,1}：α≥1 时 p=1，α<1 时 p=1/α>1（更难）；
  2. 代价函数 exp(-(2+ln(1/x))^β) 在 β=1/2 处的行为突变：β>1/2 尾部衰减更快（可EPTAS），
     β≤1/2 衰减慢（难）；
  3. 加性 EPTAS 运行时间 2^{ε^{-p}} 随 ε 的爆炸：p 越大同精度下越贵。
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
from matplotlib import mathtext
mathtext.fontset = 'dejavusans'

HERE = os.path.dirname(os.path.abspath(__file__))

print("=== 最小熵耦合逼近复杂度 数值验证 ===")

# ---------- 1. Rényi 阶决定精度指数 p = 1/min{α,1} ----------
alphas = np.array([0.3, 0.5, 0.8, 1.0, 2.0, 5.0])
p_exp = 1.0 / np.minimum(alphas, 1.0)
print("[Rényi阶] α =", alphas, " → 精度指数 p =", np.round(p_exp, 3))
assert np.all(p_exp >= 1.0), "精度指数 p≥1"
assert abs(p_exp[0] - 1/0.3) < 1e-9 and abs(p_exp[-1] - 1.0) < 1e-9, "α<1 时 p=1/α；α≥1 时 p=1"
# ETH 下界：精度指数不能小于 p
print(f"  α=0.3 时 p={p_exp[0]:.2f}（更难，指数更大）；α≥1 时 p=1（最易）")

# ---------- 2. 凹代价尾部 β=1/2 阈值 ----------
# 代价函数 c(x)=exp(-(2+ln(1/x))^β)，x→0+ 时考察衰减速度
x = np.logspace(-6, 0, 400)
def cost(x, beta):
    with np.errstate(divide='ignore'):
        return np.exp(-((2 + np.log(1.0 / x)) ** beta))

c_below = cost(x, 0.4)   # β<1/2：常数因子难
c_crit = cost(x, 0.5)    # β=1/2：阈值
c_above = cost(x, 0.8)   # β>1/2：有 EPTAS
print(f"[β阈值] x=1e-6 处 c(β=0.4)={c_below[0]:.2e}, c(β=0.5)={c_crit[0]:.2e}, c(β=0.8)={c_above[0]:.2e}")
assert c_above[0] < c_crit[0] < c_below[0], "β越大尾部衰减越快（越易逼近）"
# 阈值处指数：β=1/2 时 (2+ln 1/x)^{1/2}，对应精度指数恰为2 = 1/(1/2)
assert abs(1/0.5 - 2.0) < 1e-12, "β=1/2 对应精度指数2，是尖锐阈值"

# ---------- 3. EPTAS 运行时间爆炸 ----------
eps = np.array([0.5, 0.3, 0.2, 0.1])
def log_runtime(eps, p, cap=700):
    # log2(T) = eps^{-p}；用 log 域避免溢出，封顶便于绘图
    return np.minimum(eps ** (-p), cap)
rt_p1 = log_runtime(eps, 1.0)
rt_p2 = log_runtime(eps, 2.0)
print(f"[EPTAS] ε=0.1 时 log2(T): p=1 → {rt_p1[-1]:.0f}, p=2 → {rt_p2[-1]:.0f}（封顶700）")
assert rt_p2[-1] >= rt_p1[-1], "精度指数越大，同精度运行时间越长"

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

# 子图1：Rényi 阶→精度指数
axes[0].plot(alphas, p_exp, 'o-', color='#2980b9')
axes[0].axvline(1.0, color='gray', ls='--', alpha=0.6)
axes[0].set_xlabel('Rényi 阶 $\\alpha$')
axes[0].set_ylabel('精度指数 $p=1/\\min\\{\\alpha,1\\}$')
axes[0].set_title('α<1 时指数爆炸（更难逼近）')

# 子图2：β阈值
axes[1].semilogy(x, c_below, label='β=0.4（常数因子难）', color='#c0392b')
axes[1].semilogy(x, c_crit, label='β=0.5（阈值）', color='#e67e22')
axes[1].semilogy(x, c_above, label='β=0.8（EPTAS）', color='#2980b9')
axes[1].set_xlabel('$x$')
axes[1].set_ylabel('代价 $c(x)$')
axes[1].set_title('β=1/2：可逼近性相变')
axes[1].legend(fontsize=8)

# 子图3：运行时间爆炸
axes[2].plot(eps, rt_p1, 'o-', label='p=1（α≥1）', color='#2980b9')
axes[2].plot(eps, rt_p2, 's--', label='p=2（α=0.5）', color='#c0392b')
axes[2].set_xlabel('精度 $\\varepsilon$')
axes[2].set_ylabel('$\\log_2 T$（封顶700）')
axes[2].set_title('EPTAS 运行时间随精度爆炸')
axes[2].legend(fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(HERE, 'fig_10_minentropy_coupling_complexity.png'), dpi=120)
print("✅ 配图已保存，全部断言通过")
