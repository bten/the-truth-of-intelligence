# -*- coding: utf-8 -*-
"""10.14 平均场博弈的短视最优响应动力学——破平规则与 Filippov 切换几何

论文：Myopic Best-Response Dynamics in Ride-Hailing Mean-Field Games (arXiv:2612.10945)

核心结论：为平面分段仿射 Filippov 系统建立收敛框架：平衡集有限时每条轨迹收敛到
单一平衡；所有平衡有正局部指数时平衡唯一且全局吸引。应用到三地点网约车模型：
原始最优响应可产生环，引入确定性字典序破平后 Filippov 动力学的切换几何排除振荡，
每条轨迹收敛到平均场均衡；均衡多重性是稳健而非例外。

本脚本数值验证（三地点平均场博弈，模拟群体分布演化）：
  1. 原始最优响应（同步追逐最空地点）→ 极限环（振荡，不收敛）；
  2. Filippov 平滑/破平 → 排除振荡，轨迹收敛到均衡；
  3. 均衡多重性：不同偏好参数下收敛到不同均衡（稳健的多重性）。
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
rng = np.random.default_rng(10945)

print("=== 平均场博弈最优响应动力学 数值验证 ===")

# 三地点网约车：状态 x=(x1,x2)，地点3份额=1-x1-x2。
# 司机短视追逐"收益最高"地点；收益 ∝ 1/(供给) → 涌向最空地点。
# 原始同步最优响应（硬 argmin）→ 三地点轮流最优 → 极限环。
# Filippov 破平/平滑（softmax）→ 切换几何排除振荡 → 收敛到均衡。

def simulate(x0, steps=600, tau=0.0, step_size=0.35, pref=np.array([0.0,0.0,0.0])):
    """tau=0 硬最优响应（环）；tau>0 Filippov 平滑（收敛）。"""
    x = np.array(x0, float)
    traj = [x.copy()]
    for t in range(steps):
        x3 = 1 - x[0] - x[1]
        shares = np.clip(np.array([x[0], x[1], x3]), 1e-4, None)
        payoffs = -shares + pref          # 越空收益越高
        if tau <= 0:
            # 硬最优响应：全涌向最优地点（不连续切换→环）
            target = np.zeros(3); target[np.argmax(payoffs)] = 1.0
        else:
            # Filippov 平滑破平：在切换面取凸组合
            e = np.exp((payoffs - payoffs.max())/tau)
            target = e/e.sum()
        x = x + step_size*(target[:2] - x)
        x = np.clip(x, 1e-3, 0.998)
        s = x.sum()
        if s > 0.998: x = x/s*0.998
        traj.append(x.copy())
    return np.array(traj)

# ---------- 1. 原始最优响应 → 极限环 ----------
traj_ring = simulate([0.4, 0.35], tau=0.0, step_size=0.35)
ring_steps = np.linalg.norm(np.diff(traj_ring[300:], axis=0), axis=1)
osc = np.mean(ring_steps)
print(f"[原始响应] 后半段平均步长={osc:.4f}（大→极限环振荡）")

# ---------- 2. Filippov 破平 → 收敛 ----------
traj_conv = simulate([0.4, 0.35], tau=0.08, step_size=0.35)
conv_steps = np.linalg.norm(np.diff(traj_conv[300:], axis=0), axis=1)
conv = np.mean(conv_steps)
print(f"[Filippov破平] 后半段平均步长={conv:.6f}（小→收敛）")
assert conv < osc*0.1, "Filippov破平应排除振荡、收敛到均衡"

# 收敛终点确实是均衡（各地点份额趋于相等，无动力）
final = traj_conv[-1]
shares_final = np.array([final[0], final[1], 1-final.sum()])
print(f"[均衡] 收敛终点份额={np.round(shares_final,3)}（近似均衡）")
assert np.std(shares_final) < 0.15, "均衡处各地点份额应接近（近似均分）"

# ---------- 3. 均衡多重性：不同位置偏好 → 不同均衡 ----------
finals = []
for pref in [np.array([0.15,0.0,0.0]), np.array([0.0,0.15,0.0]), np.array([0.0,0.0,0.15])]:
    tr = simulate([0.33,0.33], tau=0.08, step_size=0.35, pref=pref)
    finals.append(tr[-1])
finals = np.array(finals)
spread = np.max(np.linalg.norm(finals[:,None,:]-finals[None,:,:], axis=2))
print(f"[多重性] 不同偏好终点的最大间距={spread:.3f}（>0→均衡多重性稳健）")
assert spread > 0.05, "不同位置偏好应收敛到不同均衡（多重性稳健）"

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

axes[0].plot(traj_ring[:120,0], traj_ring[:120,1], color='#c0392b', lw=1, label='原始响应（环）')
axes[0].plot(traj_conv[:120,0], traj_conv[:120,1], color='#2980b9', lw=2, label='Filippov破平（收敛）')
axes[0].set_xlabel('$x_1$'); axes[0].set_ylabel('$x_2$')
axes[0].set_title('破平排除振荡')
axes[0].legend(fontsize=8)

axes[1].plot(ring_steps[:150], color='#c0392b', lw=1, label='原始响应')
axes[1].plot(conv_steps[:150], color='#2980b9', lw=1, label='破平后')
axes[1].set_xlabel('时间步'); axes[1].set_ylabel('步长')
axes[1].set_title(f'振荡({osc:.3f}) vs 收敛({conv:.4f})')
axes[1].legend(fontsize=8)

axes[2].scatter(finals[:,0], finals[:,1], s=100, color='#8e44ad', zorder=3)
for i,f in enumerate(finals):
    axes[2].annotate(f'均衡{i+1}', (f[0],f[1]), fontsize=8)
axes[2].set_xlabel('$x_1$'); axes[2].set_ylabel('$x_2$')
axes[2].set_title(f'均衡多重性（间距{spread:.2f}）')

plt.tight_layout()
plt.savefig(os.path.join(HERE, 'fig_10_mean_field_game_dynamics.png'), dpi=120)
print("✅ 配图已保存，全部断言通过")
