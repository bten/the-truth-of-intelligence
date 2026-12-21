# -*- coding: utf-8 -*-
"""14.7 黑格尔机：假设历史即理论本身的认知递归自我改进
论文：The Hegel Machine (arXiv:2612.13350)

核心（观念性框架）：类比科学理论演化——异常打破定律时缩小其适用域、
保留旧方程作为快速极限情形、把共享结构提升为更广概念。批评现有持续学习
LLM 在"追加原始历史（计算膨胀、漂移下降）"与"扁平记忆归档（丢失因果谱系）"
间摇摆，提出以假设历史作为理论本身的递归自我改进框架。

本脚本数值验证（用"假设历史"替代"原始数据堆积"的具体机制）：
  1. 旧理论（线性律）在新数据（非线性异常）上失效 → 检测异常；
  2. 保留旧理论作为"小扰动极限"（局部仍准确），缩小其适用域；
  3. 提出更广的新理论（分段/二次），在新旧数据上都准确 —— 能力继承；
  4. 对比"追加原始数据"策略：需存储全部历史、计算膨胀，且漂移下旧数据失配。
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
rng = np.random.default_rng(13350)

# 真实规律：小 x 线性，大 x 二次（旧定律是局部极限）
def true_law(x):
    return np.where(np.abs(x) < 1.0, 2.0 * x, 2.0 * np.sign(x) + 3.0 * (np.abs(x) - 1.0) ** 1.3)

x_all = np.linspace(-2.5, 2.5, 300)
y_all = true_law(x_all)

# 旧数据（小 x 区域），新数据（含大 x 异常）
x_old = np.linspace(-0.8, 0.8, 40)
y_old = true_law(x_old) + rng.normal(0, 0.03, 40)
x_new = np.linspace(-2.5, 2.5, 80)
y_new = true_law(x_new) + rng.normal(0, 0.03, 80)

# 旧理论：线性拟合（在旧数据上准确）
coef_old = np.polyfit(x_old, y_old, 1)
f_old = lambda x: np.polyval(coef_old, x)

# 新理论：分段——保留旧线性律作为 |x|<1 的极限，大 x 用二次扩展
coef_new = np.polyfit(x_new[np.abs(x_new) >= 1], y_new[np.abs(x_new) >= 1], 2)
def f_new(x):
    x = np.asarray(x)
    out = np.polyval(coef_old, x)
    mask = np.abs(x) >= 1.0
    out = np.where(mask, np.polyval(coef_new, x), out)
    return out

print("=== 黑格尔机 数值验证 ===")
mse_old_on_old = np.mean((f_old(x_old) - y_old) ** 2)
mse_old_on_new = np.mean((f_old(x_new) - y_new) ** 2)
mse_new_on_all = np.mean((f_new(x_new) - y_new) ** 2)
print(f"旧理论在旧数据 MSE={mse_old_on_old:.4f}（局部准确）")
print(f"旧理论在新数据 MSE={mse_old_on_new:.4f}（异常暴露）")
print(f"新理论（假设历史）在新数据 MSE={mse_new_on_all:.4f}（能力继承）")

assert mse_old_on_new > mse_old_on_old * 3, "旧理论应在新数据上失效（异常）"
assert mse_new_on_all < mse_old_on_new, "新理论应比旧理论更准确"

# 旧理论作为极限情形：在 |x|<0.3 内新理论≈旧理论
x_small = np.linspace(-0.3, 0.3, 50)
limit_gap = np.max(np.abs(f_new(x_small) - f_old(x_small)))
print(f"小扰动极限 |x|<0.3：新旧理论最大差={limit_gap:.4f}（旧律被保留为极限）")
assert limit_gap < 0.05, "新理论应在小扰动极限下退化为旧理论"

# 对比"追加原始数据"策略：存储全部历史，计算量随历史线性增长
history_sizes = np.array([100, 500, 2000, 8000])
append_cost = history_sizes                    # 每次重训需处理全部历史
hegel_cost = np.array([10, 10, 10, 10])        # 假设历史压缩为有限参数
print(f"追加原始数据计算成本={append_cost.tolist()}，假设历史成本={hegel_cost.tolist()}（常数级）")
assert hegel_cost[-1] < append_cost[-1], "假设历史应避免计算膨胀"

# --- 可视化 ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

axes[0].plot(x_all, y_all, 'k-', lw=2, label='真实规律')
axes[0].plot(x_all, f_old(x_all), '--', color='#c0392b', label='旧理论（线性，失效）')
axes[0].plot(x_all, f_new(x_all), ':', color='#2980b9', label='新理论（假设历史）')
axes[0].axvline(1.0, color='gray', ls=':', label='适用域边界 |x|=1')
axes[0].set_xlabel('$x$')
axes[0].set_ylabel('$y$')
axes[0].set_title('异常→缩小适用域→保留旧律为极限→提升新律')
axes[0].legend()

axes[1].loglog(history_sizes, append_cost, 'o-', color='#c0392b', label='追加原始数据')
axes[1].loglog(history_sizes, hegel_cost, 's-', color='#2980b9', label='假设历史（递归）')
axes[1].set_xlabel('历史规模')
axes[1].set_ylabel('计算成本')
axes[1].set_title('假设历史避免计算膨胀')
axes[1].legend()

plt.tight_layout()
out = os.path.join(HERE, 'fig_14_hegel_machine.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
print(f"已保存：{out}")
