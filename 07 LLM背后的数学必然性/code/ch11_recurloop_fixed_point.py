# -*- coding: utf-8 -*-
"""11.14 前沿进展：Recurloop Transformer——共享权重的不动点与稳定性
论文：Recurloop Transformer: Superposition Across Depth and Tokens (arXiv:2612.03907)

核心命题：把"深度"从"堆叠许多不同权重的层"改成"同一个层反复作用"——
    h^{(t+1)} = F_theta(h^{(t)}),  h^{(0)} = x
这正是一个离散动力系统，其长期行为由 F 的雅可比谱半径 rho 决定：
  rho < 1  收敛到唯一不动点（Banach 压缩映射，误差按 rho^t 衰减）；
  rho ~ 1  临界，保留信息但易失稳；rho > 1 发散。
Recurloop 的门控 RMS 重缩放反馈 + 非对称双流复用，本质是给这个动力系统装"稳定器"，
让 rho 可控地停在临界带内，从而在固定参数量下换来更多有效计算步（更高 FLOP 效率）。

本脚本数值核验：
  1. 谱半径 rho 与迭代收敛速率的定量关系（误差 ~ rho^t）；
  2. 收敛斜率实测值是否等于理论 log(rho)；
  3. 门控 RMS 反馈如何把 rho>1 的裸发散循环拉回稳定区；
  4. 双流（token 身份 + 携带历史）如何缓解表征冲突。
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
    return fm.FontProperties(family='DejaVu Sans')


cn = get_chinese_font()
plt.rcParams['font.sans-serif'] = [cn.get_name(), 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(20261203)

# ---------- 实验 1：谱半径决定不动点收敛 ----------
d = 8
Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
x0 = rng.normal(size=d)
h_star = np.zeros(d)


def linear_orbit(rho, T=50):
    """W = Q diag(rho*s_i) Q^T，s_i in [0.4,1]，谱半径恰为 rho。"""
    s = np.linspace(0.4, 1.0, d)
    W = Q @ np.diag(rho * s) @ Q.T
    err = []
    x = x0.copy()
    for _ in range(T):
        x = W @ x
        err.append(np.linalg.norm(x - h_star))
    return np.array(err)


fig, axes = plt.subplots(2, 2, figsize=(12, 9))
ax = axes[0, 0]
for rho, c in [(0.6, '#2ca02c'), (0.9, '#1f77b4'), (1.1, '#d62728')]:
    ax.plot(linear_orbit(rho), lw=2, color=c, label=f'$\\rho={rho}$')
ax.set_yscale('log')
ax.set_xlabel('循环步数 t'); ax.set_ylabel('$\\|h^{(t)}-h^*\\|$')
ax.set_title('(a) 谱半径决定收敛 / 发散'); ax.legend(); ax.grid(alpha=.3)

# ---------- 实验 2：收敛速率斜率 = log rho ----------
ax = axes[0, 1]
rho_conv = 0.85
e = linear_orbit(rho_conv, T=40)
t = np.arange(len(e))
# 误差 e_t ~ C * rho^t，故 log(e_t) 的斜率为 log(rho)（负值）。
slope = np.polyfit(t, np.log(e + 1e-12), 1)[0]
ax.plot(t, np.log(e + 1e-12), 'o-', ms=3, color='#1f77b4', label='数值 $\\log\\|e_t\\|$')
ax.plot(t, np.log(e[0]) + t * np.log(rho_conv), 'k--', lw=2, label='理论 $\\log\\|e_0\\|+t\\log\\rho$')
ax.set_xlabel('循环步数 t'); ax.set_ylabel('$\\log\\|e_t\\|$')
ax.set_title(f'(b) 实测斜率 {slope:.4f} vs 理论 log(rho)={np.log(rho_conv):.4f}')
ax.legend(); ax.grid(alpha=.3)

# ---------- 实验 3：门控 RMS 反馈把 rho>1 拉回稳定 ----------
ax = axes[1, 0]
rho = 1.4
s = np.linspace(0.4, 1.0, d)
W = Q @ np.diag(rho * s) @ Q.T


def rms_norm(v):
    return v / (np.sqrt(np.mean(v ** 2)) + 1e-8)


for alpha in [1.0, 0.7, 0.4]:
    x = x0.copy(); nrm = []
    for _ in range(40):
        x = alpha * (W @ x) + (1 - alpha) * rms_norm(x)
        nrm.append(np.linalg.norm(x))
    ax.plot(nrm, lw=2, label=f'$\\alpha={alpha}$')
ax.set_xlabel('循环步数 t'); ax.set_ylabel('$\\|h^{(t)}\\|$')
ax.set_title('(c) 门控 RMS 反馈稳定化裸发散循环'); ax.legend(); ax.grid(alpha=.3)

# ---------- 实验 4：双流复用缓解表征冲突 ----------
ax = axes[1, 1]
T = 20
overlap_single, overlap_dual = [], []
U, _ = np.linalg.qr(rng.normal(size=(d, d)))
id_vec = U[:, 0]
hist = rng.normal(size=d)
for step in range(T):
    id_s = id_vec.copy()
    for _ in range(step + 1):
        id_s = id_s + 0.15 * hist
    overlap_single.append(abs(id_s @ hist) / (np.linalg.norm(id_s) * np.linalg.norm(hist) + 1e-9))
    overlap_dual.append(abs(id_vec @ hist) / (np.linalg.norm(id_vec) * np.linalg.norm(hist) + 1e-9))
ax.plot(overlap_single, lw=2, color='#d62728', label='单流（身份被历史污染）')
ax.plot(overlap_dual, lw=2, color='#2ca02c', label='双流（身份通道保真）')
ax.set_xlabel('循环步数 t'); ax.set_ylabel('身份-历史重叠度')
ax.set_title('(d) 双流复用保持 token 身份'); ax.legend(); ax.grid(alpha=.3)

plt.tight_layout()
out = os.path.join(HERE, 'fig_07_11_recurloop_fixed_point.png')
plt.savefig(out, dpi=120, bbox_inches='tight')
print(f'[OK] 图已保存: {out}')
print(f'[OK] 收敛斜率实测 {slope:.4f} vs 理论 log(0.85)={np.log(rho_conv):.4f}')
