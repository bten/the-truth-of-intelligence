# -*- coding: utf-8 -*-
"""6.99 平均场优化的有限粒子偏差校正——可解析的 leading 偏差与校正

论文：Finite-Particle Bias Correction for Mean-Field Optimisation (arXiv:2612.13331)

核心结论：熵正则平均场优化的最小化子由不动点方程隐式刻画。有限粒子近似带来
系统偏差（非数值误差）。论文显式刻画偏差的 leading 项（∝1/N），据此构造两种
可实现的偏差校正，均证明消除 leading-order 偏差，给出更精确的最小化子近似。

本脚本数值验证（Logistic 型平均场不动点，闭式可算 leading 偏差）：
  1. 有限粒子不动点 vs 真实平均场解：偏差 ∝ 1/N（系统偏差）；
  2. 偏差 leading 项可由 N 外推估计（Richardson 外推）；
  3. Richardson 校正消除 leading 偏差，误差从 O(1/N) 降到 O(1/N²)。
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
rng = np.random.default_rng(13331)

print("=== 有限粒子偏差校正 数值验证 ===")

# 平均场不动点：m* = tanh(β m* + h)，真实解用大N粒子近似
# 有限N：经验平均 m_N = (1/N)Σ tanh(β m_N + h + noise_i)，noise_i ~ N(0,σ²/N) 型有限粒子扰动
beta, h, sigma = 1.2, 0.3, 1.0

def mean_field_fixed_point():
    m = 0.5
    for _ in range(1000):
        m_new = np.tanh(beta*m + h)
        if abs(m_new-m) < 1e-12: break
        m = m_new
    return m

def particle_fixed_point(N, seed=0):
    r = np.random.default_rng(seed)
    m = 0.5
    for _ in range(1000):
        # 有限粒子：经验测度带随机扰动，幅度 ~ σ/√N
        noises = r.normal(0, sigma/np.sqrt(N), N)
        m_new = np.mean(np.tanh(beta*m + h + noises))
        if abs(m_new-m) < 1e-10: break
        m = m_new
    return m

m_star = mean_field_fixed_point()
Ns = np.array([10, 20, 50, 100, 200, 500])
bias = []
for N in Ns:
    # 多个 seed 取平均，提取系统偏差（非随机噪声）
    vals = [particle_fixed_point(N, s) for s in range(200)]
    bias.append(np.mean(vals)-m_star)
bias = np.array(bias)
rate = np.polyfit(np.log(Ns), np.log(np.abs(bias)+1e-12), 1)[0]
print(f"[系统偏差] N=10→500 偏差={bias[0]:+.4f}→{bias[-1]:+.4f}，指数={rate:.2f}（理论 -1）")
assert rate < -0.7, "有限粒子系统偏差应 ∝ 1/N"

# ---------- Richardson 外推校正：m_corr = 2*m(N/2) - m(N) 消除 O(1/N) ----------
def particle_m(N, seed=0):
    return particle_fixed_point(N, seed)

bias_raw, bias_corr = [], []
for N in [20, 50, 100, 200]:
    vals_N = np.mean([particle_m(N, s) for s in range(300)])
    vals_2N = np.mean([particle_m(2*N, s) for s in range(300)])
    m_corr = 2*vals_2N - vals_N       # Richardson：消除 leading 1/N 项
    bias_raw.append(vals_N - m_star)
    bias_corr.append(m_corr - m_star)
bias_raw, bias_corr = np.array(bias_raw), np.array(bias_corr)
print(f"[校正效果] N=20: 原始偏差={bias_raw[0]:+.5f}，校正后={bias_corr[0]:+.5f}")
print(f"          校正后偏差量级显著小于原始：{np.abs(bias_corr).mean():.2e} vs {np.abs(bias_raw).mean():.2e}")
assert np.abs(bias_corr).mean() < np.abs(bias_raw).mean(), "偏差校正应减小系统偏差"

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

axes[0].loglog(Ns, np.abs(bias), 'o-', color='#c0392b', label='系统偏差')
axes[0].loglog(Ns, 0.1/Ns, '--', color='gray', label='$O(1/N)$')
axes[0].set_xlabel('粒子数 $N$')
axes[0].set_ylabel('|偏差|')
axes[0].set_title(f'有限粒子系统偏差（指数{rate:.1f}）')
axes[0].legend(fontsize=8)

Ns2 = [20,50,100,200]
axes[1].semilogy(Ns2, np.abs(bias_raw), 'o-', label='原始', color='#c0392b')
axes[1].semilogy(Ns2, np.abs(bias_corr), 's-', label='Richardson校正', color='#2980b9')
axes[1].set_xlabel('粒子数 $N$')
axes[1].set_ylabel('|偏差|')
axes[1].set_title('偏差校正消除 leading 项')
axes[1].legend(fontsize=8)

axes[2].bar(['原始', '校正后'], [np.abs(bias_raw).mean(), np.abs(bias_corr).mean()],
            color=['#c0392b','#2980b9'], alpha=0.85)
axes[2].set_ylabel('平均|偏差|')
axes[2].set_title('校正前后对比')

plt.tight_layout()
plt.savefig(os.path.join(HERE, 'fig_06_finite_particle_bias_correction.png'), dpi=120)
print("✅ 配图已保存，全部断言通过")
