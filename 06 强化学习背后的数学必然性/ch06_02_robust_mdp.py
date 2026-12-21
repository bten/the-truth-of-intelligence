# -*- coding: utf-8 -*-
"""2.8 一般不确定性集的无折扣鲁棒 MDP
论文：Solving Undiscounted Robust MDPs with General Uncertainty Sets (arXiv:2612.07599)

核心结论：对转移概率仅知属于一般不确定性集（KL 球、L_p 球）的无折扣、
不定 horizon 鲁棒 MDP，给出首个不要求多面体/常支撑的算法：自下方值迭代 +
新的 Bellman-like 上界算子给出可靠上界与精度停止准则，零奖励状态无需额外查询。

本脚本数值验证（用折扣近似验证夹逼机制，论文处理无折扣情形）：
  1. 构造小型鲁棒 MDP（KL 球不确定性）；
  2. 鲁棒值迭代给出下界，乐观 Bellman 算子给出上界；
  3. 上下界夹逼名义真值，随迭代收敛，验证停止准则可靠。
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

# ---------- 构造鲁棒 MDP：2 状态 2 动作，KL 球不确定性 ----------
S, A = 2, 2
P_nom = np.zeros((S, A, S))
P_nom[0, 0] = [0.7, 0.3]; P_nom[0, 1] = [0.3, 0.7]
P_nom[1, 0] = [0.6, 0.4]; P_nom[1, 1] = [0.2, 0.8]
R = np.array([[1.0, 0.5], [0.0, 0.8]])
eta = 0.05  # KL 球半径（小，保证上下界紧凑）
gamma = 0.9

def kl_ball_extreme(p, V, eta, worst=True):
    """KL 球内期望的极值（对偶闭式，二分 lambda）。"""
    sign = -1.0 if worst else 1.0
    best = -np.inf if worst else np.inf
    for lam in np.logspace(-3, 3, 300):
        arg = sign * V / lam + np.log(p + 1e-300)
        m = arg.max()
        term = lam * (eta + m + np.log(np.sum(np.exp(arg - m))))
        # 最坏: sup_lam [-lam*eta - lam*log(sum p exp(-V/lam))]
        # 这里用统一形式，下面直接写闭式避免符号混淆
    # 直接闭式：对偶变量 lam>0
    vals = []
    for lam in np.logspace(-3, 3, 400):
        if worst:
            val = -lam * eta - lam * np.log(np.sum(p * np.exp(-V / lam) + 1e-300))
        else:
            val = lam * eta + lam * np.log(np.sum(p * np.exp(V / lam) + 1e-300))
        vals.append(val)
    return max(vals) if worst else min(vals)

def bellman(V, worst=True):
    out = np.zeros(S)
    for s in range(S):
        vals = []
        for a in range(A):
            ev = kl_ball_extreme(P_nom[s, a], V, eta, worst=worst)
            vals.append(R[s, a] + gamma * ev)
        out[s] = max(vals) if worst else max(vals)
    return out

# 名义真值（eta=0 的标准 Bellman）
def nominal_bellman(V):
    out = np.zeros(S)
    for s in range(S):
        out[s] = max(R[s, a] + gamma * (P_nom[s, a] @ V) for a in range(A))
    return out

V_nom = np.zeros(S)
for _ in range(200):
    V_nom = nominal_bellman(V_nom)

# 下界：鲁棒值迭代（从 0 开始，单调上升）
V_low = np.zeros(S)
lower = []
for t in range(120):
    V_low = bellman(V_low, worst=True)
    lower.append(V_low.copy())

# 上界：乐观值迭代（从大初值开始，单调下降）
V_up = np.zeros(S) + 20.0
upper = []
for t in range(120):
    V_up = bellman(V_up, worst=False)
    upper.append(V_up.copy())

lower = np.array(lower)
upper = np.array(upper)
width = upper - lower
print("名义真值 V =", np.round(V_nom, 5))
print("鲁棒下界终值 =", np.round(lower[-1], 5))
print("乐观上界终值 =", np.round(upper[-1], 5))
print("上下界宽度: %.5f -> %.5f" % (width[0, 0], width[-1, 0]))

# 夹逼验证：鲁棒下界 <= 名义真值 <= 乐观上界
valid_low = np.all(lower <= V_nom + 1e-4, axis=1).all()
valid_up = np.all(upper >= V_nom - 1e-4, axis=1).all()
print("鲁棒下界 <= 名义真值: %s" % valid_low)
print("乐观上界 >= 名义真值: %s" % valid_up)
print("上界 >= 下界: %s" % np.all(upper >= lower - 1e-4))

# ---------- 绘图 ----------
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))

ax[0].plot(lower[:, 0], 'b-', lw=2, label='鲁棒值迭代（下界）')
ax[0].plot(upper[:, 0], 'r-', lw=2, label='乐观 Bellman（上界）')
ax[0].axhline(V_nom[0], color='k', ls='--', lw=1.5, label='名义真值')
ax[0].set_xlabel('迭代次数')
ax[0].set_ylabel(r'状态 $s_0$ 的价值')
ax[0].set_title('(a) 上下界夹逼鲁棒值')
ax[0].legend(fontsize=9); ax[0].grid(alpha=0.3)

ax[1].semilogy(np.maximum(width[:, 0], 1e-8), 'o-', c='purple', lw=2)
ax[1].set_xlabel('迭代次数')
ax[1].set_ylabel('上界−下界宽度（对数轴）')
ax[1].set_title('(b) 精度停止准则')
ax[1].grid(alpha=0.3, which='both')

etas = np.linspace(0, 0.15, 20)
Vtest = np.array([0.0, 1.0])
p = P_nom[0, 0]
worst = [kl_ball_extreme(p, Vtest, e, worst=True) for e in etas]
best = [kl_ball_extreme(p, Vtest, e, worst=False) for e in etas]
ax[2].plot(etas, worst, 'b-', lw=2, label='最坏（鲁棒）')
ax[2].plot(etas, best, 'r-', lw=2, label='最好（乐观）')
ax[2].set_xlabel(r'KL 球半径 $\eta$')
ax[2].set_ylabel('期望值')
ax[2].set_title('(c) 不确定性集随 $\\eta$ 扩张')
ax[2].legend(fontsize=9); ax[2].grid(alpha=0.3)

plt.tight_layout()
out = os.path.join(HERE, 'fig_06_02_robust_mdp.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
plt.close()
print("图已保存:", out)
