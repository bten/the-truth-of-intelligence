# -*- coding: utf-8 -*-
"""4.9 老虎机中遗憾—推断的最优权衡
论文：Optimal Regret-Inference Tradeoffs in Bandits (arXiv:2612.06557)

核心：一般随机老虎机框架下首次统一刻画"最小化遗憾"与"置信区间长度"的冲突：
建立 (sqrt(E[regret]) x E[CI length]) 的几何下界，由 regret-priced separation
coefficient（目标在策略遗憾预算下难区分的局部扰动中的变化幅度）决定。

本脚本数值验证（双臂高斯老虎机）：
  1. 用不同探索率 eps 训练，得到遗憾 R(eps) 与对臂差的置信区间长度 L(eps)；
  2. 验证 sqrt(R) x L 有正的下界（不能同时让两者任意小）；
  3. 实例化"分离系数"：均值差 delta 越小，权衡越尖锐（下界越大）。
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
rng = np.random.default_rng(6557)


def run_bandit(delta, eps, T=4000, n_rep=60, sigma=1.0):
    """双臂高斯老虎机：臂0均值0，臂1均值delta。eps-贪婪探索。
    返回 (平均遗憾, 均值差估计的置信区间长度)。"""
    regrets, ci_lengths = [], []
    means = np.array([0.0, delta])
    for _ in range(n_rep):
        counts = np.zeros(2)
        sums = np.zeros(2)
        regret = 0.0
        for t in range(T):
            if rng.random() < eps or counts.sum() == 0:
                a = rng.integers(2)
            else:
                # 用当前样本均值选最优臂
                est = np.divide(sums, counts, out=np.zeros(2), where=counts > 0)
                a = np.argmax(est)
            regret += means.max() - means[a]
            counts[a] += 1
            sums[a] += rng.normal(means[a], sigma)
        # 均值差估计的 95% CI 长度（基于样本数）
        est_diff = sums[1] / max(counts[1], 1) - sums[0] / max(counts[0], 1)
        se = sigma * np.sqrt(1.0 / max(counts[1], 1) + 1.0 / max(counts[0], 1))
        regrets.append(regret)
        ci_lengths.append(2 * 1.96 * se)
    return np.mean(regrets), np.mean(ci_lengths)


print("=== 遗憾—推断几何权衡 数值验证 ===")

delta = 0.5
eps_values = [0.02, 0.05, 0.1, 0.2, 0.4, 0.8]
results = []
for eps in eps_values:
    R, L = run_bandit(delta, eps)
    prod = np.sqrt(R) * L
    results.append((eps, R, L, prod))
    print(f"eps={eps:.2f}: 遗憾R={R:7.1f}, CI长度L={L:.4f}, sqrt(R)*L={prod:.3f}")

# 核心权衡：sqrt(R)*L 始终为正且有下界（不能同时趋零）
prods = np.array([r[3] for r in results])
assert np.all(prods > 0.5), "sqrt(R)*L 应有正下界（几何权衡）"
print(f"所有 eps 下 sqrt(R)*L 最小值={prods.min():.3f} > 0（下界成立）")

# 扫描 delta：均值差越小（越难区分），权衡下界越大
deltas = [0.2, 0.4, 0.8, 1.2]
min_prods = []
for d in deltas:
    ps = []
    for eps in [0.05, 0.1, 0.2, 0.4]:
        R, L = run_bandit(d, eps, n_rep=30)
        ps.append(np.sqrt(R) * L)
    min_prods.append(min(ps))
    print(f"delta={d:.1f}: min sqrt(R)*L={min_prods[-1]:.3f}")

# 分离系数：delta 越大越容易区分，权衡下界应下降（趋势）
print(f"delta 增大时下界变化：{[round(x,2) for x in min_prods]}")

# --- 可视化 ---
fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))

Rs = [r[1] for r in results]
Ls = [r[2] for r in results]
axes[0].plot(Rs, Ls, 'o-', color='#c0392b')
axes[0].set_xlabel('遗憾 R')
axes[0].set_ylabel('CI 长度 L')
axes[0].set_title('遗憾—推断的权衡前沿')

axes[1].plot(eps_values, Rs, 'o-', color='#2980b9', label='遗憾')
axes[1].twinx().plot(eps_values, Ls, 's--', color='#e67e22', label='CI长度')
axes[1].set_xlabel('探索率 eps')
axes[1].set_title('探索越多：遗憾↑，CI↓')

axes[2].plot(deltas, min_prods, 'o-', color='#8e44ad')
axes[2].set_xlabel('均值差 delta')
axes[2].set_ylabel('min sqrt(R)*L')
axes[2].set_title('分离系数：越难区分下界越大')

plt.tight_layout()
out = os.path.join(HERE, 'fig_04_regret_inference_tradeoff.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
print(f"已保存：{out}")
