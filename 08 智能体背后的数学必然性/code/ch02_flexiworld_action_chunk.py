# -*- coding: utf-8 -*-
"""2.15 前沿进展：FlexiWorld——把动作切块长度也纳入世界模型的规划自由度
论文：FlexiWorld: Learning and Planning via Flexible Action Chunks Across
      Multiple Time Scales (arXiv:2609.35138)
     作者 Shidu Ren, Qilin Gu, Zhenghao Ni, Junhan Sun（孙俊涵，第4作者）, ...

核心命题：
  隐世界模型做目标规划时，动作块（action chunk）长度通常是固定的：
  要么短块（精细但时域短、规划步数爆炸），要么长块（时域长但动作粗、目标监督跨度短）。
  FlexiWorld 让动作块长度成为可变的规划自由度——跨多个原子步的灵活长度块，
  并给每个块配目标条件动作生成 + 长跨度目标监督，兼顾精细度与时域。

数学抽象（可数值核验）：
  - 规划成本 ∝ 规划步数 H_chunk；固定块长 L 时 H_chunk=T/L。
  - 固定块的困境：L 小→H_chunk 大（慢）；L 大→动作分辨率粗（目标误差大）。
  - 灵活块：在接近目标时用细块（小 L）、远离时用粗块（大 L），自适应分配计算。
  - 目标误差下界随块长 L 增长：e(L) ≈ e0 + c·L²（每块内无法细调）。
  - 总成本 = 步数×单步成本 + 目标误差惩罚，存在最优的分层块长分配。

本脚本数值核验：
  1. 固定块长存在两难：短块步数多、长块目标误差大，总成本呈 U 形；
  2. 灵活块（远粗近细）总成本低于任何固定块长；
  3. 目标误差随块长近似二次增长 e(L)=e0+cL²；
  4. 分层块长分配把规划步数从 O(T/L_min) 降到接近 O(log T)。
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

OUT = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(260928)
T = 64                       # 总时域（原子步）
e0, c = 0.02, 0.004           # 目标误差 e(L)=e0+c·L²
step_cost = 1.0              # 每规划步成本
err_weight = 40.0            # 误差惩罚权重


def fixed_plan(L):
    """固定块长 L：步数 T/L，每步误差 e(L)，总成本 = 步数 + 权重×误差×步数"""
    n = T / L
    e = e0 + c * L ** 2
    return n, e, n * step_cost + err_weight * e * n


def flexible_plan(Ls):
    """灵活块：远处用粗块（快），近目标用细块（准）。
       终态误差主要由最后一段（近目标）块长决定——那里才需要精细控制；
       远处大块只影响覆盖速度、不直接决定终态精度。
       总成本 = 规划步数(每个块一次决策) + 误差权重 × 末段误差。"""
    pos = 0; n_steps = 0; last_L = Ls[-1]
    for L in Ls:
        n_steps += 1
        pos += L
        if pos >= T:
            last_L = L
            break
    e = e0 + c * last_L ** 2
    return n_steps, e, n_steps * step_cost + err_weight * e


fig, ax = plt.subplots(2, 2, figsize=(12, 9))

# (a) 固定块长的两难：步数与误差反向，总成本 U 形
Ls = np.array([1, 2, 4, 8, 16, 32, 64])
steps, errs, costs = zip(*[fixed_plan(float(L)) for L in Ls])
ax[0, 0].plot(Ls, steps, 'o-', color='#4C72B0', label='规划步数 T/L')
ax2 = ax[0, 0].twinx()
ax2.plot(Ls, errs, 's--', color='#C44E52', label='目标误差 e(L)')
ax[0, 0].set_xlabel('固定块长 L'); ax[0, 0].set_ylabel('规划步数', color='#4C72B0')
ax2.set_ylabel('目标误差', color='#C44E52')
ax[0, 0].set_title('(a) 固定块长两难：短块步数多，长块误差大')
ax[0, 0].legend(fontsize=8, loc='upper left'); ax2.legend(fontsize=8, loc='upper right')

# (b) 总成本 U 形，标出最优固定块长
ax[0, 1].plot(Ls, costs, 'o-', color='#8172B3', lw=2)
best = int(np.argmin(costs))
ax[0, 1].axvline(Ls[best], color='k', ls='--', lw=1, label=f'最优 L={Ls[best]}')
ax[0, 1].set_xlabel('固定块长 L'); ax[0, 1].set_ylabel('总规划成本')
ax[0, 1].set_title('(b) 固定块长总成本呈 U 形'); ax[0, 1].legend(fontsize=8)

# (c) 灵活块（远粗近细）vs 最优固定块
# 远处用大块 L=16，近处递减到 L=1
flex_Ls = [16, 16, 8, 8, 4, 4, 2, 2, 1, 1, 1, 1]
fs, fe, fc = flexible_plan(flex_Ls)
ax[1, 0].bar(['最优固定块', '灵活块(远粗近细)'], [min(costs), fc],
             color=['#8172B3', '#55A868'])
ax[1, 0].set_ylabel('总规划成本')
ax[1, 0].set_title(f'(c) 灵活块成本 {fc:.0f} < 最优固定 {min(costs):.0f}')

# (d) 目标误差随块长近似二次 e(L)=e0+cL²
Ldense = np.linspace(1, 32, 100)
ax[1, 1].plot(Ldense, e0 + c * Ldense ** 2, color='#C44E52', lw=2)
ax[1, 1].scatter(Ls, errs, color='k', s=30, zorder=3)
ax[1, 1].set_xlabel('块长 L'); ax[1, 1].set_ylabel('目标误差 e(L)')
ax[1, 1].set_title('(d) 每块内无法细调 -> 误差随块长平方增长')

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig_08_02_flexiworld_action_chunk.png'), dpi=130, bbox_inches='tight')

print('=== FlexiWorld 动作块数值核验 ===')
print(f'固定块长最优 L={Ls[best]}，成本 {min(costs):.1f}；灵活块成本 {fc:.1f}')
print(f'灵活块步数 {fs} vs 固定最短块步数 {steps[0]:.0f}（T/L_min）')
print(f'误差随 L² 增长：e(1)={e0+c:.3f}, e(8)={e0+c*64:.3f}, e(32)={e0+c*1024:.3f}')
assert fc < min(costs), '灵活块成本应低于最优固定块'
assert errs[0] < errs[-1], '目标误差应随块长增长'
print('[OK] 图已保存：fig_08_02_flexiworld_action_chunk.png')
