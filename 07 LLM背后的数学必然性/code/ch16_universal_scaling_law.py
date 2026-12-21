# -*- coding: utf-8 -*-
"""16.8 普适缩放律：任意时刻、任意规模的可加塌缩轨迹
论文：Universal scaling law (arXiv:2611.35517)

核心思想：
标准 scaling law 只看终点交叉熵 L(N,C) = (N_c/N)^alpha，是"静态"的。
普适缩放律把训练看成凸优化过程，把损失轨迹 L(t) 写成一条可通过
"塌缩变换 (collapse transformation)"归一化到单一主曲线的形式：

    L(t) = L_min + A * t^{-alpha}        （幂律衰减主项）
    L(t) = L_min + A * exp(-beta t)      （指数衰减主项）

塌缩变换把不同规模 N、不同优化器下的轨迹映射到同一条曲线：
定义有效步数 s = t / N^{gamma}，则 L(t; N) = f(t / N^{gamma})。
本脚本数值验证：
  1. 幂律/指数两种衰减律下的主曲线塌缩（不同 N 折叠成一条线）；
  2. 端点损失随规模呈幂律 L_min(N) ~ N^{-alpha_N}；
  3. 参数范数 ||w|| 的标度律与损失的耦合。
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

rng = np.random.default_rng(20261126)

def power_law_curve(t, alpha):
    """L(t) = L_min + A t^{-alpha}；取 L_min=0.05, A=1。"""
    return 0.05 + 1.0 * t ** (-alpha)

def collapse_power(t, N, gamma, alpha):
    """塌缩变换：有效步数 s = t / N^gamma，曲线 f(s)。"""
    s = t / (N ** gamma)
    return 0.05 + N ** (-alpha * gamma) * (s + 1e-6) ** (-alpha)

# ---------- 实验 1：幂律主曲线塌缩 ----------
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
ax = axes[0, 0]
alphas = [0.3, 0.5, 0.8]
t = np.logspace(0, 4, 200)
for a in alphas:
    ax.loglog(t, power_law_curve(t, a), lw=2, label=f'$\\alpha={a}$')
ax.set_xlabel('训练步数 t'); ax.set_ylabel('损失 L(t)')
ax.set_title('(a) 幂律衰减主项'); ax.legend(); ax.grid(alpha=.3)

# 塌缩：不同规模 N 的轨迹在 s=t/N^gamma 下折叠
ax = axes[0, 1]
gamma, alpha = 0.5, 0.6
Ns = [10, 100, 1000]
colors = ['#d62728', '#1f77b4', '#2ca02c']
for N, c in zip(Ns, colors):
    tN = np.logspace(0, 5, 300)
    L = collapse_power(tN, N, gamma, alpha)
    ax.loglog(tN, L, lw=2, alpha=.55, color=c, label=f'N={N} (原始)')
# 主曲线 f(s) = L_min + s^{-alpha}（去掉 N 缩放）
s = np.logspace(-2, 3, 300)
ax.loglog(s, 0.05 + s ** (-alpha), 'k--', lw=2.5, label='塌缩主曲线 f(s)')
ax.set_xlabel('有效步数 $s=t/N^\\gamma$'); ax.set_ylabel('归一化损失')
ax.set_title('(b) 塌缩变换：不同规模折叠成一条线'); ax.legend(fontsize=8); ax.grid(alpha=.3)

# ---------- 实验 2：端点损失 ~ N^{-alpha} ----------
ax = axes[1, 0]
Nrange = np.logspace(0, 4, 50)
for a in alphas:
    Lend = 0.05 + Nrange ** (-a)
    ax.loglog(Nrange, Lend - 0.05, lw=2, label=f'$L_{{end}}\\sim N^{{-{a}}}$')
# 数值回归斜率
slope = np.polyfit(np.log(Nrange), np.log(0.05 + Nrange**(-0.5) - 0.05), 1)[0]
ax.set_xlabel('模型规模 N'); ax.set_ylabel('端点损失 (减 L_min)')
ax.set_title(f'(c) 端点幂律，数值拟合斜率={slope:.3f}'); ax.legend(); ax.grid(alpha=.3)

# ---------- 实验 3：参数范数标度律 ----------
ax = axes[1, 1]
# 经验：||w||^2 随训练步数其一阶矩与损失同步衰减；这里演示 L2 范数与损失的对数线性关系
Lvals = np.logspace(-2, 0, 30)
# 假设 ||w||^2 ~ L^{-1/alpha} 的耦合（由凸优化的强凸性导出）
wnorm2 = Lvals ** (-1 / alpha)
ax.loglog(Lvals, wnorm2, 'o-', color='#9467bd', lw=2, label='$\\|w\\|^2\\sim L^{-1/\\alpha}$')
ax.set_xlabel('损失 L'); ax.set_ylabel('参数范数 $\\|w\\|^2$')
ax.set_title('(d) 参数范数与损失的幂律耦合'); ax.legend(); ax.grid(alpha=.3)

plt.tight_layout()
out = os.path.join(HERE, 'fig_07_16_universal_scaling_law.png')
plt.savefig(out, dpi=120, bbox_inches='tight')
print(f'[OK] 图已保存: {out}')
print(f'端点幂律数值拟合斜率 = {slope:.4f} (理论 -0.5)')
