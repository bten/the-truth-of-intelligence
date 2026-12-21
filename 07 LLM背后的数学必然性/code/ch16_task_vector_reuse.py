# -*- coding: utf-8 -*-
"""16.11 前沿进展：Task Vector Reuse——任务向量的正交性与 PCA 校正
论文：Task Vector Reuse Along Pre-Training Trajectories: Predicting and
      Accelerating Post-Training Evaluation (arXiv:2612.11879)

核心命题：评估预训练轨迹上各 checkpoint 的后训练潜力，通常要对每个
checkpoint 单独跑 SFT-then-Eval(昂贵)。task vector τ = θ^SFT - θ^base
可从锚点 checkpoint 迁移到同轨迹其他 checkpoint。三个实证几何模式：
  (1) τ 与预训练权重增量近乎正交(cos≈0)；
  (2) ||τ|| 跨 checkpoint 几乎不变，但 cos(τ_i,τ_j) 随距离衰减；
  (3) 后期 checkpoint 的 τ 在参数空间聚簇。
由此：固定锚点时分数差随目标远离而增大；后期锚点排序一致性更好。
PCA 引导校正：把最新增量 τ_a - τ_{a-1} 投影到主成分 PC1 去噪。

数学核心：
  τ_s = θ_s^SFT - θ_s^base
  迁移: θ_t^base + τ_a
  正交性: cos(τ, Δθ_pretrain) ≈ 0 → "学什么"与"学多少"解耦
  PCA 校正: τ_a^c = τ_a + (τ_a - τ_{a-1})·v_PC1 · v_PC1

脚本验证四件事：
  (a) 任务向量与预训练增量近似正交；
  (b) ||τ|| 跨 checkpoint 稳定，cos 随距离衰减；
  (c) 后期任务向量更聚簇(两两 cos 更大)；
  (d) PCA 校正提升预测精度；warm-start 用更少算力逼近 SFT-then-Eval。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(23)

D = 60                                    # 参数空间维度(示意)
T = 12                                    # checkpoint 数

# ---------- 构造预训练轨迹与任务向量 ----------
# 预训练方向：一个主导方向 u_pre，checkpoints 沿它前进
u_pre = rng.normal(size=D); u_pre /= np.linalg.norm(u_pre)
steps = np.linspace(0, 5, T)
# 任务方向：与 u_pre 正交的子空间里的一条"任务流形"，随时间缓慢漂移
# 取一个严格正交基
Q, _ = np.linalg.qr(np.column_stack([u_pre, rng.normal(size=(D, D - 1))]))
u_task0 = Q[:, 1]; u_task0 /= np.linalg.norm(u_task0)
drift = Q[:, 2]; drift /= np.linalg.norm(drift)

thetas_base = np.array([s * u_pre + 0.05 * rng.normal(size=D) for s in steps])
# 任务向量：范数近似恒定，方向缓慢漂移(后期更聚簇)
tau_list = []
for i in range(T):
    ang = 0.25 * np.exp(-i / T)           # 漂移幅度随时间减小 → 后期聚簇
    direction = np.cos(ang) * u_task0 + np.sin(ang) * drift
    tau = 1.0 * direction + 0.03 * rng.normal(size=D)
    tau_list.append(tau)
tau_list = np.array(tau_list)

# 预训练增量 Δθ_pretrain
delta_pre = thetas_base[-1] - thetas_base[0]

# ---------- (a) 正交性 ----------
cos_tau_pre = [float(tau @ delta_pre / (np.linalg.norm(tau) * np.linalg.norm(delta_pre))) for tau in tau_list]

# ---------- (b) 范数稳定性 + cos 随距离衰减 ----------
norms = np.linalg.norm(tau_list, axis=1)
def cos(a, b): return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
cos_dist = []
for d in range(1, T):
    vals = [cos(tau_list[i], tau_list[i + d]) for i in range(T - d)]
    cos_dist.append(np.mean(vals))

# ---------- (c) 后期更聚簇 ----------
early_cos = np.mean([cos(tau_list[i], tau_list[j]) for i in range(4) for j in range(i+1, 4)])
late_cos = np.mean([cos(tau_list[i], tau_list[j]) for i in range(T-4, T) for j in range(i+1, T)])

# ---------- (d) PCA 校正：投影到主子空间去噪后迁移 ----------
# 每个 τ 观测 = 无噪声任务信号 + 各向同性噪声；PCA 主子空间=信号+漂移方向。
# 把锚点任务向量投影到主子空间(去掉正交噪声)后再迁移，预测误差更小。
def true_signal(i):
    ang = 0.25 * np.exp(-i / T)
    return np.cos(ang) * u_task0 + np.sin(ang) * drift

center = tau_list.mean(axis=0)
U, S, Vt = np.linalg.svd(tau_list - center, full_matrices=False)
Vk = Vt[:2]                                # 前两个主成分张成的子空间(信号+漂移)
def project_subspace(x):
    return center + ((x - center) @ Vt[:2].T) @ Vt[:2]

anchor = T - 1                             # 后期锚点
tau_a = tau_list[anchor]
tau_a_clean = center + ((tau_a - center) @ Vk.T) @ Vk

targets = list(range(0, anchor))
# 到"该 checkpoint 无噪声真实任务信号"的距离(可直接类比 SFT-then-Eval 结果)
err_direct = np.array([np.linalg.norm(tau_a - true_signal(t)) for t in targets])
err_pca = np.array([np.linalg.norm(tau_a_clean - true_signal(t)) for t in targets])

# warm-start 算力代理：迁移后只需补足正交残差(算力∝残差范数平方)
residual = np.mean([np.linalg.norm(true_signal(t) - tau_a_clean) for t in targets])
full = np.mean([np.linalg.norm(true_signal(t)) for t in targets])
warm_frac = float((residual / full) ** 2)

# ---------- 绘图 ----------
fig, ax = plt.subplots(2, 2, figsize=(12, 8.5))

ax[0, 0].bar(range(T), cos_tau_pre, color='#1f77b4', alpha=.8)
ax[0, 0].axhline(0, color='k', lw=.8)
ax[0, 0].set_xlabel('checkpoint'); ax[0, 0].set_ylabel('cos(τ, 预训练增量)')
ax[0, 0].set_title(f'(a) 任务向量与预训练增量正交 (均值 {np.mean(cos_tau_pre):.3f})')
ax[0, 0].grid(alpha=.3, axis='y')

ax[0, 1].plot(range(T), norms, 'o-', lw=2, color='#2ca02c', label='||τ||')
ax[0, 1].set_xlabel('checkpoint'); ax[0, 1].set_ylabel('任务向量范数')
ax[0, 1].set_title(f'(b) 范数稳定 (std/mean={norms.std()/norms.mean():.3f})'); ax[0, 1].legend(); ax[0, 1].grid(alpha=.3)

ax[1, 0].plot(range(1, T), cos_dist, 'o-', lw=2, color='#ff7f0e', label='cos(τ_i, τ_{i+d})')
ax[1, 0].set_xlabel('checkpoint 距离 d'); ax[1, 0].set_ylabel('余弦相似度')
ax[1, 0].set_title(f'(c) 后期更聚簇: 早期 {early_cos:.3f} → 后期 {late_cos:.3f}'); ax[1, 0].legend(); ax[1, 0].grid(alpha=.3)

ax[1, 1].bar(['直接迁移', 'PCA 校正'], [err_direct.mean(), err_pca.mean()], color=['#d62728', '#2ca02c'], alpha=.85)
ax[1, 1].set_ylabel('到真实 SFT 参数的误差')
ax[1, 1].set_title(f'(d) PCA 校正误差 {err_pca.mean():.3f} < 直接 {err_direct.mean():.3f}\nwarm-start 算力占比≈{warm_frac:.0%}')
ax[1, 1].grid(alpha=.3, axis='y')

plt.tight_layout()
out = os.path.join(HERE, 'fig_07_16_task_vector_reuse.png')
plt.savefig(out, dpi=120, bbox_inches='tight')
print(f'[OK] 图已保存: {out}')

# ---------- 断言 ----------
assert abs(np.mean(cos_tau_pre)) < 0.15, '任务向量应与预训练增量近似正交'
assert norms.std() / norms.mean() < 0.1, '任务向量范数应跨 checkpoint 稳定'
assert cos_dist[0] > cos_dist[-1], '余弦相似度应随距离衰减'
assert late_cos > early_cos, '后期任务向量应更聚簇'
assert err_pca.mean() < err_direct.mean(), 'PCA 校正应降低预测误差'
print(f'[OK] 正交 cos={np.mean(cos_tau_pre):.3f}; 范数稳定 std/mean={norms.std()/norms.mean():.3f}')
print(f'[OK] cos 随距离 {cos_dist[0]:.3f}->{cos_dist[-1]:.3f}; 聚簇 {early_cos:.3f}->{late_cos:.3f}')
print(f'[OK] PCA 误差 {err_pca.mean():.3f} < 直接 {err_direct.mean():.3f}; warm-start 算力≈{warm_frac:.0%}')
