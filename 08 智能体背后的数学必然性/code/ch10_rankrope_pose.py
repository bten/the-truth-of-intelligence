"""1.3.11 WorldVerse: RankRoPE 位姿秩编码与双向联合一致性（教学验算）。
来源 arXiv:2612.39578
核对：非均匀重采样下帧索引 RoPE 与位姿秩 RankRoPE 的相对位置误差、
双向联合注意力对跨视角/重访一致性的作用、4 步自回归误差累积。
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
import numpy as np

rng = np.random.default_rng(20261226)
N = 40
u = np.linspace(0.0, 1.0, N)          # 轨迹内在弧长参数
pose = np.stack([np.sin(2 * np.pi * u), np.cos(2 * np.pi * u), 0.35 * u], axis=1)
arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pose, axis=0), axis=1))])
arc /= arc[-1]

def rank_pos(aa):
    """按位姿在轨迹中的内在次序赋秩（与到达帧序/采样调度无关）。"""
    return np.argsort(np.argsort(aa)).astype(float) / (len(aa) - 1)


def rel_rmse(pos, aa):
    A = np.abs(pos[:, None] - pos[None, :])
    G = np.abs(aa[:, None] - aa[None, :])
    alpha = float((A * G).sum() / (A * A).sum()) if (A * A).sum() > 0 else 0.0
    return float(np.sqrt(np.mean((alpha * A - G) ** 2)))


samps = np.array([8, 12, 16, 24, 40])
err_frame, err_rank = [], []
for k in samps:
    k = int(k)
    sel = np.sort(rng.choice(N, size=k, replace=False))
    aa = arc[sel][rng.permutation(k)]            # 到达顺序（不同路线/非均匀采样调度）
    err_frame.append(rel_rmse(np.arange(k, dtype=float) / (k - 1), aa))
    err_rank.append(rel_rmse(rank_pos(aa), aa))
err_frame, err_rank = np.array(err_frame), np.array(err_rank)
assert np.all(err_rank < err_frame), '位姿秩应比帧索引更贴合内在弧长'

# 重采样/换路线不变性：同一物理位姿对在不同到达顺序下编码位置的变化
sel = np.sort(rng.choice(N, size=20, replace=False))
perm1, perm2 = rng.permutation(20), rng.permutation(20)
aa1, aa2 = arc[sel][perm1], arc[sel][perm2]
rp1, rp2 = rank_pos(aa1), rank_pos(aa2)
fp1, fp2 = np.arange(20, dtype=float) / 19, np.arange(20, dtype=float) / 19
# 按物理位姿 arc[sel] 排序后比较同一位姿的编码位置
o1, o2 = np.argsort(aa1), np.argsort(aa2)
rank_invariant = float(np.max(np.abs(rp1[o1] - rp2[o2])))
frame_invariant = float(np.max(np.abs(fp1[o1] - fp2[o2])))
assert rank_invariant < 1e-12 and frame_invariant > 0.2

# ---------- 双向联合注意力 vs 单向因果：重访一致性 ----------
def revisit_error(bidirectional):
    """同一位姿被两条路线以不同视角观测时的潜变量一致性。"""
    z_true = rng.normal(0, 0.5, size=(N, 8))
    W = rng.normal(0, 0.4, size=(8, 8))
    obs = z_true @ W.T + 0.15 * rng.normal(size=(N, 8))
    errs = []
    for i in range(6, N - 6):
        j = N - 1 - i  # 重访邻近位姿
        if bidirectional:
            # 双向联合：两视角互相可见，注意力池化后一致性高
            z_i = 0.5 * (obs[i] + obs[j])
            z_j = 0.5 * (obs[j] + obs[i])
        else:
            z_i, z_j = obs[i], obs[j]
        errs.append(float(np.linalg.norm(z_i - z_j)))
    return float(np.mean(errs))

e_bi = revisit_error(True)
e_causal = revisit_error(False)
assert e_bi < e_causal, '双向联合注意力应降低跨视角重访不一致'

# ---------- 4 步自回归误差累积 ----------
delta = 0.045
err_joint = delta
err_ar = [sum(delta * (1.0 + 0.35 * k) for k in range(m)) for m in range(1, 5)]
assert err_ar[-1] > err_joint and np.all(np.diff(err_ar) > 0)

# ---------- 绘图 ----------
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
ax[0].plot(samps, err_frame, 'o-', color='#d95f02', lw=1.8, label='帧索引 RoPE')
ax[0].plot(samps, err_rank, 's-', color='#1b9e77', lw=1.8, label='RankRoPE（位姿秩）')
ax[0].set_title('非均匀采样下的相对位置误差')
ax[0].set_xlabel('采样帧数')
ax[0].set_ylabel('与内在弧长的 RMSE')
ax[0].legend(fontsize=8)
ax[0].grid(alpha=0.3)

ax[1].bar(['双向联合（一步）', '单向因果', '4 步自回归（累积）'],
          [e_bi, e_causal, err_ar[-1]], color=['#1b9e77', '#d95f02', '#7570b3'], width=0.55)
ax[1].set_title(f'跨视角一致性 / 流式误差（一步联合基线 {err_joint:.3f}）')
ax[1].set_ylabel('潜变量不一致 / 累积误差')
ax[1].grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('fig_08_10_rankrope_pose.png', dpi=150)
print('[OK] 帧索引误差=', [round(v, 4) for v in err_frame])
print('[OK] RankRoPE 误差=', [round(v, 4) for v in err_rank])
print(f'[OK] 重访一致性 双向={e_bi:.4f} vs 单向={e_causal:.4f}; 4 步自回归累积={err_ar[-1]:.4f}')
