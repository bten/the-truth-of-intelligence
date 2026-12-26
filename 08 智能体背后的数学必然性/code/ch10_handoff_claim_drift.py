"""3.3.8 State in Plain Words: 交接压缩、主张状态漂移与级联误差（教学验算）。
来源 arXiv:2612.40097
核对：压缩率与状态标签丢失/无根据迁移的单调关系、主题全可检索下仍发生推理反转、
以及保留状态标签对级联误差的抑制。
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
import numpy as np

rng = np.random.default_rng(20261226)
LABELS = ['requirement', 'suggestion', 'open question', 'conclusion']
N = 4000
true_label = rng.integers(0, 4, size=N)


def drift_rate(rho, keep_label=False):
    """rho=交接压缩率 |Y|/|X|；压缩越狠，主张状态标签越易丢失。"""
    q_keep = (1.0 - 0.85 * (1.0 - rho)) if keep_label else (1.0 - 0.95 * (1.0 - rho))
    q_keep = float(np.clip(q_keep, 0.02, 1.0))
    shift = rng.random(N) < (1.0 - q_keep)
    # 无根据迁移偏向 suggestion / conclusion（弱化约束、强化断言）
    targets = np.where(rng.random(N) < 0.6, 1, 3)
    out = np.where(shift, targets, true_label)
    return float(np.mean(out != true_label)), out


rhos = np.linspace(0.05, 0.95, 10)
p_drift = np.array([drift_rate(r)[0] for r in rhos])
p_drift_keep = np.array([drift_rate(r, True)[0] for r in rhos])
assert np.all(np.diff(p_drift) <= 1e-9), '压缩率上升应降低漂移'
assert np.all(p_drift_keep <= p_drift + 1e-9), '保留标签应抑制漂移'

# 标定到论文单步 16.8% 附近的压缩工作点（仅作机制演示）
rho_work = 0.82
p_single, out_single = drift_rate(rho_work)

# ---------- 主题全可检索下的全文级推理反转 ----------
# 每个任务含 M 个主张；证据向量 e 完整保留（H(topic|Y)=0），但主张状态标签决定行动门槛
M = 8
E = rng.normal(0, 1, size=(N, 3))
w0 = np.array([1.0, 0.4, -0.2])
score = E @ w0
a_star = score > 0.0
shift_mat = rng.random((N, M)) < p_single
shift_any = shift_mat.any(axis=1)
# requirement→suggestion 把约束降格，抬高行动门槛（证据本身未变）
threshold = np.where(shift_any, 1.8, 0.0)
a_hat = score > threshold
reversal = float(np.mean(a_hat != a_star))
assert 0.25 < reversal < 0.40, '主题全可检索时仍应有与论文 32.7% 同量级的反转'
assert p_single > 0.10 and reversal > p_single * 2
# 保留标签后反转率显著下降
shift_keep_mat = rng.random((N, M)) < drift_rate(rho_work, True)[0]
reversal_keep = float(np.mean(a_star != (score > np.where(shift_keep_mat.any(axis=1), 1.8, 0.0))))
assert reversal_keep < reversal

# ---------- 多步交接的级联误差 ----------
steps = np.arange(1, 11)
cascade_none = 1.0 - (1.0 - p_single) ** steps
cascade_keep = 1.0 - (1.0 - drift_rate(rho_work, True)[0]) ** steps
assert np.all(cascade_keep <= cascade_none)

# ---------- 绘图 ----------
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
ax[0].plot(rhos, p_drift, 'o-', color='#d95f02', lw=1.8, label='不保留状态标签')
ax[0].plot(rhos, p_drift_keep, 's-', color='#1b9e77', lw=1.8, label='显式保留状态标签')
ax[0].axhline(0.168, color='#7570b3', linestyle='--', lw=1.2, label='论文单步 16.8% 参照')
ax[0].set_title('交接压缩率与无根据主张状态迁移')
ax[0].set_xlabel('压缩率 $\\rho=|Y|/|X|$')
ax[0].set_ylabel('标签漂移概率')
ax[0].legend(fontsize=8)
ax[0].grid(alpha=0.3)

ax[1].plot(steps, cascade_none, 'o-', color='#d95f02', lw=1.8, label='无标签保留（级联）')
ax[1].plot(steps, cascade_keep, 's-', color='#1b9e77', lw=1.8, label='保留标签')
ax[1].axhline(reversal, color='#377eb8', linestyle=':', lw=1.4,
              label=f'主题全可检索下反转 {reversal:.1%}（保留标签 {reversal_keep:.1%}）')
ax[1].set_title('多步交接的级联误差与可逆检索局限')
ax[1].set_xlabel('交接步数 $k$')
ax[1].set_ylabel('错误决策 / 漂移累积概率')
ax[1].legend(fontsize=8)
ax[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('fig_08_10_handoff_claim_drift.png', dpi=150)
print(f'[OK] 单步漂移={p_single:.4f}（论文 16.8% 参照），保留标签={drift_rate(rho_work, True)[0]:.4f}')
print(f'[OK] 主题全可检索下推理反转={reversal:.4f} / 保留标签={reversal_keep:.4f}（论文 32.7% 参照）')
print(f'[OK] 10 步级联误差 无标签={cascade_none[-1]:.4f} / 保留标签={cascade_keep[-1]:.4f}')
