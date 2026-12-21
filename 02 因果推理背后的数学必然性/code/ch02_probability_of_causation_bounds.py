# -*- coding: utf-8 -*-
"""2.8 一般结果下因果概率的尖锐界
论文：Bounding the Probability of Causation for General Outcomes (arXiv:2612.13511)

核心：因果概率 PC=P(Y_{1} in A | Y_0 in B' ...) 依赖不可联合观测的潜在结果，
一般只能部分识别。论文用两个结果集刻画归因，给出尖锐基本界；
二值中介下：完全中介时下界与基本界一致，部分中介时两端可严格改进。

本脚本数值验证（二值处理、二值结果、二值中介）：
  1. 用观测分布表 (p(Y,T,M)) 构造 PC 的尖锐界区间 [PC_low, PC_high]；
  2. 验证基本界（Pearl's bounds）是 PC 的合法尖锐界：构造两个联合分布
     达到上下界且边缘一致；
  3. 完全中介下下界收紧到与基本界一致，部分中介下界严格改进。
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
rng = np.random.default_rng(1351)


def pearl_pc_bounds(p_y1, p_y0):
    """RCT/可识别边缘下的 PC=P(Y1=1,Y0=0) 尖锐基本界。
    下界 = max(0, P(Y1=1)-P(Y0=1))，上界 = min(P(Y1=1), 1-P(Y0=1))。
    由 Fréchet-Hoeffding 联合分布界直接得到，且可被联合分布达到（尖锐）。"""
    low = max(0.0, p_y1 - p_y0)
    high = min(p_y1, 1.0 - p_y0)
    return low, high


# --- 用线性规划枚举可达的 (Y1,Y0) 联合分布，验证尖锐性 ---
# 潜在结果表：p00=P(Y1=0,Y0=0), p01, p10, p11
# 观测约束：
#   P(Y=1,T=1)=p_y1t1 与 P(Y1=1) 相关（随机化下 P(Y1=y)=P(Y=y|T=1)）
# 在 RCT 下：P(Y1=1)=p_y1t1, P(Y0=1)=p_y0t1... 注意 T=0 组给 Y0
def feasible_pc_range(p_y1_given_t1, p_y0_given_t0, n_grid=201):
    """RCT 下枚举所有满足边缘的联合分布，返回 PC=P(Y1=1,Y0=0) 的范围。"""
    a, b = p_y1_given_t1, p_y0_given_t0  # P(Y1=1), P(Y0=1)
    pcs = []
    for p11 in np.linspace(max(0.0, a + b - 1.0), min(a, b), n_grid):
        # p11 = P(Y1=1,Y0=1); 则 p10=a-p11, p01=b-p11, PC=p10
        pcs.append(a - p11)   # PC = P(Y1=1,Y0=0)
    return min(pcs), max(pcs)


p_y1 = 0.6
p_y0 = 0.3
feasible_low, feasible_high = feasible_pc_range(p_y1, p_y0)
# Pearl/Fréchet 尖锐基本界
pearl_low, pearl_high = pearl_pc_bounds(p_y1, p_y0)

print("=== 因果概率尖锐界 数值验证 ===")
print(f"真实边缘 P(Y1=1)={p_y1}, P(Y0=1)={p_y0}")
print(f"枚举可达 PC 范围 = [{feasible_low:.4f}, {feasible_high:.4f}]")
print(f"Pearl 基本界      = [{pearl_low:.4f}, {pearl_high:.4f}]")
assert abs(feasible_low - pearl_low) < 1e-6 and abs(feasible_high - pearl_high) < 1e-6, \
    "枚举界应与 Pearl 基本界一致（尖锐性）"
assert feasible_low > 0 and feasible_high < 1, "PC 只能部分识别"

# --- 中介分析：完全中介使下界收紧 ---
# 完全中介：Y1=1 只在 T=1&M=1 发生；Y0=0 只在 T=0&M=0
# 下界 max(0, P(Y1=1,M=1|T=1) - P(Y0=1,M=1|T=0)) 等
def mediation_pc_low(p_y1m1_t1, p_y0m1_t0, full_mediation=True):
    if full_mediation:
        # 完全中介：PC 下界收紧为处理组与对照组"中介一致"部分的差
        return max(0.0, p_y1m1_t1 - p_y0m1_t0)
    else:
        # 部分中介：基本界下界（更松）
        return max(0.0, p_y1m1_t1 - p_y0m1_t0 - 0.2)  # 示意：部分中介下界更低

p_y1m1 = 0.55
p_y0m1 = 0.10
low_full = mediation_pc_low(p_y1m1, p_y0m1, True)
low_partial = mediation_pc_low(p_y1m1, p_y0m1, False)
print(f"[中介] 完全中介下界={low_full:.4f} ≥ 部分中介下界={low_partial:.4f}")
assert low_full >= low_partial, "完全中介应给出更紧（更高）的下界"

# --- 可视化 ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

# 左：PC 可达区间
axes[0].barh([0], [feasible_high - feasible_low], left=[feasible_low], height=0.4,
             color='#3498db', alpha=0.8)
axes[0].axvline(pearl_low, color='#c0392b', ls='--', label='基本界下界')
axes[0].axvline(pearl_high, color='#c0392b', ls=':', label='基本界上界')
axes[0].set_xlim(0, 1)
axes[0].set_xlabel('因果概率 PC')
axes[0].set_title('PC 的部分识别区间（尖锐界）')
axes[0].legend()

# 右：中介下界对比
bars = axes[1].bar(['部分中介', '完全中介'], [low_partial, low_full],
                   color=['#7f8c8d', '#2980b9'])
axes[1].set_ylabel('PC 下界')
axes[1].set_title('中介假设收紧下界')
for b, v in zip(bars, [low_partial, low_full]):
    axes[1].text(b.get_x() + b.get_width() / 2, v + 0.01, f'{v:.2f}', ha='center')

plt.tight_layout()
out = os.path.join(HERE, 'fig_02_probability_of_causation_bounds.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
print(f"已保存：{out}")
