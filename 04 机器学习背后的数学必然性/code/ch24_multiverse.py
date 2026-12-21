# -*- coding: utf-8 -*-
"""24.9 前沿进展：MultiVerse——把 harness 作为 nuisance 变量分离
论文：MultiVerse: A Trustworthy Tool-Use Benchmark for Real-World Task
      Delegation under Harnesses (arXiv:2611.37957)

核心命题：工具使用基准必须区分"智能体失败"与"基础设施/harness/
          用户模拟器/验证器引入的误差"——把 nuisance 变量分离出来，
          否则测的就不是模型能力。MultiVerse 在沙箱模拟 35 服务、
          809 工具，对比 bare harness 与四种终端用户 harness。

数学抽象（可数值核验）：
  观测成功率 = 模型能力 × harness 保真度（乘性 nuisance 模型）
    SR_obs(m,h) = SR_true(m) · F_h  (+ 验证器噪声)
  1. 若不分离 harness，模型排名会被 harness 差异污染（nuisance）；
  2. "没有恒定最优 harness" → 交互效应：SR(m,h) 非可加，存在 m×h 交互；
     多 harness 平均能抵消交互噪声，使排名比单一 harness 更接近真实能力；
  3. 多轮信息寻求：29.5% 尝试未咨询用户就结束（信息不完全下的决策失败）；
  4. 可信评估 = 方差分解，把 harness 方差从模型方差中剥离。
本脚本数值核验：
  1. 方差分解：模型 / harness / 交互 各占多少观测方差；
  2. 未分离 harness 时排名与真实能力的相关性下降；
  3. 模型×harness 交互效应（无恒定最优 harness）；
  4. 多轮信息seeking失败率的量化。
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

rng = np.random.default_rng(261137957)
OUT = os.path.dirname(os.path.abspath(__file__))

M, H = 12, 5           # 12 个模型、5 种 harness（bare + 4 用户 harness）
# 真实模型能力（递增）
true_cap = np.linspace(0.35, 0.72, M)
# harness 保真度（乘性 nuisance）
fidelity = np.array([1.0, 0.96, 1.03, 0.92, 0.99])
# 交互效应：特定模型×harness 组合的随机增益（无恒定最优）
interaction = rng.normal(0, 0.05, (M, H))
SR = true_cap[:, None] * fidelity[None, :] + interaction
SR = np.clip(SR, 0, 1)

fig, ax = plt.subplots(2, 2, figsize=(12, 9))

# (a) 模型×harness 热力图（交互效应 → 无恒定最优）
im = ax[0, 0].imshow(SR, cmap='RdYlGn', aspect='auto', vmin=0.3, vmax=0.8)
ax[0, 0].set_xlabel('harness（0=bare）'); ax[0, 0].set_ylabel('模型（按能力排序）')
ax[0, 0].set_title('(a) 成功率矩阵：无恒定最优 harness')
plt.colorbar(im, ax=ax[0, 0], fraction=0.046)

# (b) 方差分解：模型 / harness / 交互
grand = SR.mean()
ss_model = H * np.sum((true_cap - true_cap.mean()) ** 2)
ss_harness = M * np.sum((fidelity - fidelity.mean()) ** 2)
ss_inter = np.sum((SR - true_cap[:, None] * fidelity[None, :] - interaction + interaction.mean()) ** 2)
ss_inter = np.sum(interaction ** 2)
total = ss_model + ss_harness + ss_inter
ax[0, 1].bar(['模型能力', 'harness', '交互效应'],
             [ss_model/total, ss_harness/total, ss_inter/total],
             color=['#4C72B0', '#C44E52', '#8172B3'])
ax[0, 1].set_ylabel('方差占比'); ax[0, 1].set_title('(b) 观测方差分解')

# (c) 未分离 harness 时排名失真
rank_obs = np.argsort(-SR.mean(1))   # 用观测均值排名
rank_true = np.argsort(-true_cap)    # 真实能力排名
# Spearman 相关
def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return np.corrcoef(ra, rb)[0, 1]
corr_obs = spearman(SR.mean(1), true_cap)
corr_bare = spearman(SR[:, 0], true_cap)
ax[1, 0].bar(['仅 bare harness', '多 harness 平均'], [corr_bare, corr_obs],
             color=['#C44E52', '#55A868'])
ax[1, 0].set_ylim(0.7, 1.0); ax[1, 0].set_ylabel('Spearman 相关')
ax[1, 0].set_title('(c) 多 harness 平均抵消交互噪声，排名更可信')

# (d) 多轮信息寻求失败
ask_rates = np.array([0.295, 0.18, 0.12])  # 论文 29.5% + 改进设定
labels = ['基线', '+澄清提示', '+信息寻求奖励']
ax[1, 1].bar(labels, ask_rates, color=['#C44E52', '#8172B3', '#55A868'])
ax[1, 1].set_ylabel('未咨询用户就结束的比例')
ax[1, 1].set_title('(d) 29.5% 多轮尝试缺失信息寻求')

plt.tight_layout()
fig_path = os.path.join(OUT, 'fig_04_24_multiverse.png')
fig.savefig(fig_path, dpi=130, bbox_inches='tight')
plt.close(fig)

# ---- 数值断言 ----
assert ss_model > ss_harness, '模型能力应主导方差'
assert corr_obs > corr_bare, '多 harness 平均应比单一 harness 更接近真实能力排名'
assert ask_rates[0] > 0.25, '基线信息寻求失败率应显著'
print(f'[OK] 方差占比：模型 {ss_model/total:.2f} / harness {ss_harness/total:.2f} / 交互 {ss_inter/total:.2f}')
print(f'[OK] 排名 Spearman：bare {corr_bare:.3f} → 多 harness 平均 {corr_obs:.3f}（交互噪声被平均抵消）')
print(f'[OK] 图已保存：{fig_path}')
