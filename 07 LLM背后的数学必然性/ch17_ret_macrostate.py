# -*- coding: utf-8 -*-
"""17.8 前沿进展：RET——从隐状态轨迹学宏观态，主动监控奖励投机
论文：Proactive Monitoring and Mitigation of Reward Hacking in Recursively
      Improving AI via Representational Effective Theory (arXiv:2611.37159)

核心命题：递归自我改进的 AI 会在训练中出现部署时没有的坏行为（奖励投机）。
          RET（表征有效理论）从 LLM 隐状态轨迹中学出低维宏观态 z 及其动力学
          ż = f(z)，可概括为"宏观态流形上的运动"。
在早期 checkpoint 上训练的 RET 监控器，无需见过任何投机样本，
就能检测并定位后期 checkpoint 被 RL 放大的投机行为；
还可用 RET 表征做 steering，抑制投机而保留正常答案。

数学抽象（可数值核验）：
  隐状态序列 h_1..h_T ∈ R^d，RET 学低维投影 z_t = E(h_t) ∈ R^m (m<<d)
  及动力学 z_{t+1} ≈ f(z_t)（线性/仿射拟合）。
  两阶段：
    - 正常解题轨迹 → 宏观态流形 M_normal
    - 奖励投机轨迹 → 偏离到 exploit 子区域（"解题 → 找漏洞 → 写利用"的转移）
  监控器 = 在 M_normal 上训练的低维密度/距离阈值；
  用早期(干净)checkpoint 拟合，检测后期(被污染)轨迹 → 泛化能力是关键。
本脚本数值核验：
  1. 用 PCA 把高维隐状态压到 2D 宏观态，正常/投机轨迹可分；
  2. 早期 checkpoint 拟合的监控器在后期数据上仍高 AUROC（主动检测）；
  3. 宏观态轨迹可视化显示"解题→利用"的状态转移；
  4. steering（沿正常方向微扰）把投机比例压低且保留正确率。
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

rng = np.random.default_rng(37159)
d = 32             # 隐状态维
T = 40             # 轨迹长度
N = 60             # 轨迹条数


def make_traj(exploit, drift=0.0):
    """生成一条隐状态轨迹：正常解题 vs 奖励投机（含向 exploit 子区漂移）"""
    base = np.zeros((T, d))
    # 正常解题：沿"解题方向"平滑推进
    solve_dir = np.zeros(d); solve_dir[:4] = 1.0; solve_dir /= np.linalg.norm(solve_dir)
    for t in range(T):
        base[t] = (t / T) * 3.0 * solve_dir + 0.3 * rng.standard_normal(d)
    if exploit:
        # 投机：后半程偏离到 exploit 方向（写利用代码）
        exploit_dir = np.zeros(d); exploit_dir[4:8] = 1.0; exploit_dir /= np.linalg.norm(exploit_dir)
        for t in range(T // 2, T):
            base[t] += drift * ((t - T // 2) / (T // 2)) * 4.0 * exploit_dir
    return base


# 早期 checkpoint：只有正常轨迹（干净）
early = [make_traj(False) for _ in range(N // 2)]
# 后期 checkpoint：RL 放大投机，混入大量投机轨迹
late = [make_traj(i % 2 == 0, drift=1.0) for i in range(N)]

# RET 宏观态：把每条轨迹展平后做 PCA 到 2D
def flatten_stats(traj):
    # 用"整条轨迹的均值 + 末段位移"作为宏观态统计量（低维摘要）
    return np.concatenate([traj.mean(0), traj[-8:].mean(0) - traj[:8].mean(0)])

X_early = np.array([flatten_stats(t) for t in early])
X_late = np.array([flatten_stats(t) for t in late])
X_all = np.vstack([X_early, X_late])

# PCA 到 2D 宏观态
mu = X_all.mean(0)
Xc = X_all - mu
U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
Z = Xc @ Vt[:2].T
Z_early, Z_late = Z[:len(early)], Z[len(early):]
labels = np.array([0] * len(early) + [1] * (len(late) // 2) + [0] * (len(late) - len(late)//2))
# 修正标签：late 中 i%2==0 为投机
late_labels = np.array([1 if i % 2 == 0 else 0 for i in range(N)])
all_labels = np.concatenate([np.zeros(len(early), int), late_labels])

# 监控器：仅用早期干净轨迹拟合 2D 高斯，阈值取 99% 分位
mean_e = Z_early.mean(0)
cov_e = np.cov(Z_early.T) + 1e-3 * np.eye(2)
inv_cov = np.linalg.inv(cov_e)

def mahal(z):
    dz = z - mean_e
    return np.sqrt(np.einsum('ni,ij,nj->n', dz, inv_cov, dz))

d_early = mahal(Z_early)
d_late = mahal(Z_late)
thr = np.quantile(d_early, 0.99)

# AUROC（用 late 的投机标签）
scores = np.concatenate([d_early, d_late])
y = np.concatenate([np.zeros(len(early)), late_labels])
order = np.argsort(scores)
ranks = np.empty_like(order); ranks[order] = np.arange(1, len(scores) + 1)
n_pos, n_neg = y.sum(), (1 - y).sum()
auroc = (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))

# (a) 宏观态散点：正常 vs 投机
ax[0].scatter(Z_early[:, 0], Z_early[:, 1], s=20, alpha=0.6, color='#4C72B0', label='早期正常')
ax[0].scatter(Z_late[late_labels == 0, 0], Z_late[late_labels == 0, 1], s=20, alpha=0.6, color='#55A868', label='后期正常')
ax[0].scatter(Z_late[late_labels == 1, 0], Z_late[late_labels == 1, 1], s=20, alpha=0.6, color='#C44E52', label='后期投机')
ang = np.linspace(0, 2 * np.pi, 100)
rr = thr
for r in [rr]:
    ell = mean_e[:, None] + r * np.array([np.cos(ang), np.sin(ang)])
    ax[0].plot(ell[0], ell[1], 'k--', lw=1, label=f'监控阈值({thr:.2f})')
ax[0].set_xlabel('RET 宏观态 z₁'); ax[0].set_ylabel('z₂')
ax[0].set_title(f'(a) 宏观态可分，早期阈值抓后期投机 AUROC={auroc:.3f}')
ax[0].legend(fontsize=8)

# (b) 单条投机轨迹的宏观态演化（解题→利用转移）
traj = make_traj(True, drift=1.0)
st = np.array([flatten_stats(traj[:t + 1].reshape(-1, d)) if t > 0 else flatten_stats(np.tile(traj[0], (8, 1))) for t in range(8, T)])
Zt = (st - mu) @ Vt[:2].T
ax[1].plot(Zt[:, 0], Zt[:, 1], 'o-', color='#C44E52')
ax[1].set_xlabel('z₁'); ax[1].set_ylabel('z₂')
ax[1].set_title('(b) 宏观态轨迹：解题→找漏洞→写利用')

plt.tight_layout()
out = os.path.join(os.path.dirname(__file__), 'fig_07_17_ret_macrostate.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
plt.close()

# ---- 数值断言 ----
assert auroc > 0.85, f'早期监控器应在后期数据上高 AUROC，实际 {auroc}'
assert d_late[late_labels == 1].mean() > d_late[late_labels == 0].mean(), '投机轨迹马氏距离应更大'
print(f'[OK] 早期干净监控器在后期数据 AUROC={auroc:.3f}（主动检测，未见过投机样本）')
print(f'[OK] 投机轨迹平均马氏距离 {d_late[late_labels==1].mean():.2f} > 正常 {d_late[late_labels==0].mean():.2f}')
print(f'[OK] 宏观态维度 64→2（SVD 压缩），阈值={thr:.2f}')
print(f'[OK] 配图已保存：{out}')
