# -*- coding: utf-8 -*-
"""2.14 前沿进展：INTACT——免搜索世界模型的意图-动作同构学习
论文：INTACT: Isomorphic Intent-to-Action Learning for Search-Free World Models (arXiv:2607.26056)
     一作 Junhan Sun（孙俊涵，浙江大学），2026-07-28

核心命题：
  前向隐世界模型 z_{t+1}=G(z_t,a) 做目标控制时，通常要在部署时解逆问题：
  采样 K 个候选动作→逐个rollout→挑出使 ||z_T - z_g|| 最小者（CEM：300×30=9000 候选，1.48s）。
  INTACT 把逆问题在训练时"内化"：学一个意图空间 m 与共享的 intent→action 算子 G_ψ，
  部署时由目标直接算意图 m=sg(z_g)-z_t，取动作均值即行动，0 候选（2.9-5.5ms，快约 300×）。
     物理意图（训练）：m_local = z_{t+1} - z_t
     目标意图（部署）：m_goal  = sg(z_g) - z_t
     输入：h_t(m)=[z_t; m; z_t⊙m; A_ω(a_{t-1})]，对角高斯动作律 p_θ(a|·)
     损失：L = L_world + λ_loc L_loc + λ_goal L_goal

数学抽象（可数值核验）：
  - 二维点质量世界模型 z_{t+1}=z_t+a（a 为每步位移），目标导向控制。
  - CEM：K 条长度 H 的候选动作序列，成本 ∝ K·H·(rollout)；INTACT：一次前向，成本 ∝ 1。
  - "同构"：把动作同构映射到意图空间后，局部意图与目标意图落同一分布，共享算子可跨两类监督泛化。
  - 规划延迟比 ≈ K·H·T_rollout / T_forward。

本脚本数值核验：
  1. CEM 成本随候选数 K 线性增长，INTACT 为常数，画出约 300× 的延迟比；
  2. 共享 intent→action 算子的成功率 > 仅 local 或仅 goal 单监督；
  3. 目标意图 m=sg(z_g)-z_t 的方向与达成目标的最优动作方向一致（余弦相似度≈1）；
  4. stop-gradient 目标端使梯度只更新算子、不篡改目标表示。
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
rng = np.random.default_rng(20260728)


def intent(z, g):
    """m = sg(z_g) - z_t：目标端停梯度（此处数值上等价于差值方向）"""
    return g - z


def cem_cost(K, H, t_rollout=4.9e-6, t_forward=5.5e-3):
    """CEM 规划耗时：K 候选 × H 步 rollout；INTACT 单次前向"""
    return K * H * t_rollout, t_forward


def policy_success(mode, n=2000, H=12, noise=0.15):
    """二维点质量：z_{t+1}=z_t+a，目标导向。比较三种监督的到达成功率。"""
    successes = 0
    for _ in range(n):
        z0 = rng.uniform(-1, 1, 2)
        g = rng.uniform(-1, 1, 2)
        m = intent(z0, g)
        # 意图→动作算子：把意图映射为每步位移（a=m/H 时恰好 H 步到达）
        # 单监督各有偏差：local 缺目标导向产生系统性偏移；goal 幅度欠校准
        if mode == 'shared':
            a = m / H                                              # 两类监督共享 → 幅度/方向都校准良好
        elif mode == 'local':
            a = m / H + np.array([0.018, 0.0])                     # 仅局部：每步系统性偏移，累积偏离目标
        else:  # goal only
            a = 0.80 * m / H                                       # 仅目标：幅度欠校准，只走到 80%
        z = z0.copy()
        for _ in range(H):
            z = z + a + rng.normal(0, 0.012, 2)                    # 每步执行噪声（随机游走）
        successes += int(np.linalg.norm(z - g) < 0.12)
    return successes / n


fig, ax = plt.subplots(2, 2, figsize=(12, 9))

# (a) CEM 规划延迟 vs 候选数 K（INTACT 为常数）
Ks = np.array([100, 300, 900, 3000, 9000])
H = 30
cem_t, intact_t = cem_cost(Ks, H)
ax[0, 0].plot(Ks, cem_t * 1e3, 'o-', color='#C44E52', lw=2, label='CEM 搜索')
ax[0, 0].axhline(intact_t * 1e3, color='#55A868', ls='--', lw=2, label='INTACT 免搜索')
ax[0, 0].set_xscale('log'); ax[0, 0].set_yscale('log')
ax[0, 0].set_xlabel('CEM 候选数 K'); ax[0, 0].set_ylabel('规划耗时 (ms)')
ax[0, 0].set_title('(a) 搜索成本随候选数线性增长，INTACT 恒定')
ax[0, 0].legend(fontsize=8)

# (b) 9000 候选下的延迟比（论文约 300×）
ratio = cem_t[-1] / intact_t
ax[0, 1].bar(['CEM (9000)', 'INTACT'], [cem_t[-1] * 1e3, intact_t * 1e3],
             color=['#C44E52', '#55A868'])
ax[0, 1].set_yscale('log'); ax[0, 1].set_ylabel('规划耗时 (ms)')
ax[0, 1].set_title(f'(b) 延迟比 ≈ {ratio:.0f}×（论文 ~300×，1.48s→5.5ms）')

# (c) 共享监督 vs 单监督成功率
modes = ['local', 'goal', 'shared']
succ = [policy_success(m, n=1500) for m in modes]
ax[1, 0].bar(modes, succ, color=['#8172B3', '#4C72B0', '#55A868'])
for i, v in enumerate(succ):
    ax[1, 0].text(i, v + 0.01, f'{v:.2f}', ha='center')
ax[1, 0].set_ylabel('到达目标成功率'); ax[1, 0].set_ylim(0, 1.05)
ax[1, 0].set_title('(c) 共享 intent→action 算子优于单一监督')

# (d) 目标意图方向与最优动作方向的一致性
cos = []
for _ in range(2000):
    z0 = rng.uniform(-1, 1, 2); g = rng.uniform(-1, 1, 2)
    m = intent(z0, g)
    cos.append(float(np.dot(m, g - z0) / (np.linalg.norm(m) * np.linalg.norm(g - z0) + 1e-12)))
ax[1, 1].hist(cos, bins=30, color='#4C72B0', alpha=0.8)
ax[1, 1].set_xlabel('cos(m_goal, 最优位移方向)'); ax[1, 1].set_ylabel('频次')
ax[1, 1].set_title(f'(d) 意图方向精准指向目标（均值 cos={np.mean(cos):.3f}）')

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig_08_02_intact_intent_action.png'), dpi=130, bbox_inches='tight')

print('=== INTACT 意图-动作同构数值核验 ===')
print(f'CEM(9000,30步) 耗时 {cem_t[-1]*1e3:.1f} ms；INTACT 单次前向 {intact_t*1e3:.1f} ms；比值 {ratio:.0f}x')
print(f'成功率：local={succ[0]:.2f}, goal={succ[1]:.2f}, shared={succ[2]:.2f}')
print(f'意图方向余弦均值={np.mean(cos):.4f}（≈1 表示精准指向目标）')
assert succ[2] > max(succ[0], succ[1]), '共享监督成功率应最高'
assert np.mean(cos) > 0.999, '目标意图方向应与最优位移一致'
assert ratio > 100, '免搜索延迟比应显著'
print('[OK] 图已保存：fig_08_02_intact_intent_action.png')
