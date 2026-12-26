"""2.3.8 RSIBench: harness 自改进接受规则的单调性反例与留出泛化（教学验算）。
来源 arXiv:2612.41450
核对：训练任务提升不保证留出任务提升（单调性反例）、
以及独立验证筛选的示例效果。
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
import numpy as np

rng = np.random.default_rng(20261226)
R = 12  # 自改进轮数

def lift_curve(genuine, overfit, gate=False):
    """genuine: 通用改进幅度；overfit: 对训练轨迹的过拟合幅度。"""
    rng = np.random.default_rng(88)
    tr, he = [0.0], [0.0]
    for t in range(R):
        d_gen = genuine * (0.55 ** (t / 3.0))
        d_over = overfit * (0.85 ** t)
        d_tr = d_gen + d_over + rng.normal(0, 0.08)
        d_he = d_gen - 1.6 * d_over + rng.normal(0, 0.12)
        d_val = d_gen - 1.6 * d_over + rng.normal(0, 0.15)
        if d_tr <= 0 or (gate and d_val < 0):
            d_tr, d_he = 0.0, 0.0
        tr.append(tr[-1] + d_tr)
        he.append(he[-1] + d_he)
    return np.array(tr), np.array(he)

# 两个模型画像：泛化型 vs 过拟合型（对应论文中不同模型的 RSI lift 差异）
tr_gen, he_gen = lift_curve(1.3, 0.25)
tr_ovf, he_ovf = lift_curve(0.35, 1.25)
tr_gate, he_gate = lift_curve(0.35, 1.25, gate=True)

# 单调性反例：至少一轮训练提升但留出下降
violations = np.where((np.diff(tr_ovf) > 0) & (np.diff(he_ovf) < 0))[0]
assert len(violations) > 0, '应存在训练升/留出降的单调性反例'
assert he_gen[-1] > he_ovf[-1], '泛化型最终留出提升应高于过拟合型'
assert all(np.all(np.diff(x)>=0) for x in (tr_gen,tr_ovf,tr_gate))
assert he_gate[-1] > he_ovf[-1]

# 相关性：训练提升与留出提升的相关系数受过拟合强度控制
def corr_train_held(overfit):
    xs, ys = [], []
    for _ in range(200):
        g = rng.uniform(0.0, 1.0)
        o = rng.uniform(0.0, overfit)
        xs.append(g + o)
        ys.append(g - 1.6 * o)
    return float(np.corrcoef(xs, ys)[0, 1])

c_low = corr_train_held(0.2)
c_high = corr_train_held(1.5)
assert c_low > c_high, '过拟合越强，训练与留出提升相关性越低'

# 论文参照：Claude Opus 5 +8.33pp；GPT-5.5 整体 +0.55pp、Science 留出 -8.33pp
paper_lifts = {'Claude Opus 5': 8.33, 'GPT-5.5 总体': 0.55, 'GPT-5.5 Science 留出': -8.33}
assert paper_lifts['GPT-5.5 Science 留出'] < 0 < paper_lifts['Claude Opus 5']

# ---------- 绘图 ----------
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
ax[0].plot(np.arange(R + 1), tr_ovf, 'o-', color='#d95f02', lw=1.6, label='训练任务（过拟合型）')
ax[0].plot(np.arange(R + 1), he_ovf, 's-', color='#e6ab02', lw=1.6, label='留出任务（过拟合型）')
ax[0].plot(np.arange(R + 1), he_gen, '^-', color='#1b9e77', lw=1.6, label='留出任务（泛化型）')
ax[0].axhline(0, color='k', lw=0.8)
ax[0].set_title('训练接受规则不具备单调性（反例）')
ax[0].set_xlabel('自改进轮次 $t$')
ax[0].set_ylabel('相对初始 harness 的得分变化')
ax[0].legend(fontsize=8)
ax[0].grid(alpha=0.3)

ax[1].bar(['过拟合（无门禁）', '过拟合 + 验证筛选', '泛化型'],
          [he_ovf[-1], he_gate[-1], he_gen[-1]],
          color=['#d95f02', '#377eb8', '#1b9e77'], width=0.55)
ax[1].axhline(0, color='k', lw=0.8)
ax[1].set_title(f'最终 RSI lift；训练–留出相关性 {c_low:.2f}→{c_high:.2f}')
ax[1].set_ylabel('留出任务提升')
ax[1].grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('fig_08_10_rsibench_harness.png', dpi=150)
print(f'[OK] 单调性反例轮次={violations.tolist()[:5]}（共 {len(violations)} 轮）')
print(f'[OK] 最终留出 lift 泛化型={he_gen[-1]:.3f}, 过拟合={he_ovf[-1]:.3f}, 门禁={he_gate[-1]:.3f}')
print(f'[OK] 训练–留出相关性 低过拟合={c_low:.3f} / 高过拟合={c_high:.3f}')
