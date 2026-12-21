# -*- coding: utf-8 -*-
"""6.9 前沿进展：ECOS——探索校准的在线自蒸馏
论文：ECOS: Exploration-Calibrated On-Policy Self-Distillation (arXiv:2612.09310)

核心命题：奖励外推 (reward extrapolation) 放大教师-学生的 log-prob 差距，
能提供更判别性的稠密监督；但外推目标会把学生生成分布推向低熵，一旦熵骤降
(sampling 近确定性、输出短而退化) 就发生"熵坍塌"，且跨 seed 极不稳定。
ECOS 对每个外推目标估计其对生成熵的一阶/局部影响 (熵通量)，只保留与教师
熵下降一致的目标；对过度降熵者解一个"最小前向 KL + 熵预算"校准，
得到一个指数倾斜 (exponential tilt / 温度缩放) 目标。

数学核心：
  外推分布   q_w(v) ∝ p(v) · exp(w · a_v)      (a_v 为 token 优势)
  生成熵     H(q) = -Σ_v q(v) log q(v)
  局部熵通量 H(q_w) ≈ H(p) - 0.5·Var_p(a)·w^2   (w 小时)
  熵预算     H(q) >= H_teacher - Delta
  最小 KL 校准在指数族内的解是温度倾斜 q_T ∝ q_w^(1/T)，
  用二分求 T 使 H(q_T) 恰好回到熵预算边界。

脚本验证四件事：
  (a) 外推强度 w 增大 → 生成熵单调下降，越过阈值即"坍塌"；
  (b) 局部熵通量估计与真实熵下降在中小 w 下吻合；
  (c) 指数倾斜校准把越界目标拉回熵预算，且 KL 代价最小；
  (d) 多 seed 下未校准有显著坍塌率，校准后坍塌率归零、方差下降。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(42)

# ---------- 基础分布：教师输出分布 p 与 token 优势 a ----------
K = 12                                  # 词表规模（示意）
logits_p = np.array([2.2, 1.8, 1.5, 1.1, 0.7, 0.4, 0.1, -0.2, -0.6, -1.0, -1.5, -2.0])
p = np.exp(logits_p - logits_p.max()); p /= p.sum()   # 教师分布
a = np.array([1.6, 1.4, 1.1, 0.8, 0.5, 0.2, -0.1, -0.4, -0.7, -1.0, -1.3, -1.6])  # 优势

def entropy(q):
    q = np.asarray(q, dtype=float)
    q = q[q > 0]
    return float(-(q * np.log(q)).sum())

def tilted(w, base=p, adv=a):
    """指数倾斜 q_w ∝ base · exp(w·adv)。"""
    u = base * np.exp(w * adv)
    return u / u.sum()

H_teacher = entropy(p)
Delta = 0.35 * H_teacher                # 允许的熵下降预算（教师相对）
H_ref = H_teacher - Delta                # 熵下界

# ---------- (a) 外推强度 → 熵坍塌 ----------
ws = np.linspace(0, 4, 60)
H_ext = np.array([entropy(tilted(w)) for w in ws])

# ---------- (b) 局部熵通量：dH/dw = -Cov_q(log p, a) - w·Var_q(a) ----------
# 对 q_w ∝ p·exp(w·a) 的指数族，生成熵对 w 的导数可精确写出；
# ECOS 的"熵通量"正是这个一阶量，用于判断某外推目标会不会过度降熵。
lp = np.log(p)
def entropy_flux(w):
    q = tilted(w)
    cov = float(q @ ((lp - q @ lp) * (a - q @ a)))
    var = float(q @ (a - q @ a) ** 2)
    return -cov - w * var

h = 1e-4
flux_num = np.array([(entropy(tilted(w + h)) - entropy(tilted(w - h))) / (2 * h) for w in ws])
flux_ana = np.array([entropy_flux(w) for w in ws])
flux_err = float(np.max(np.abs(flux_num - flux_ana)))
# 用熵通量积分重建熵曲线（应几乎逐点重合）
H_recon = np.array([H_teacher + np.trapezoid(flux_ana[:i + 1], ws[:i + 1]) if i > 0 else H_teacher
                    for i in range(len(ws))])
recon_err = float(np.max(np.abs(H_recon - H_ext)))

# ---------- (c) 最小 KL 校准：二分温度 T 使熵回到 H_ref ----------
def calibrate_T(w, target=H_ref):
    """对越界的外推目标 q_w 做温度倾斜 q^(1/T)，求最小 KL(即最小 T)使熵>=target。"""
    q_w = tilted(w)
    if entropy(q_w) >= target:
        return 1.0
    lo, hi = 1.0, 40.0
    for _ in range(80):
        T = 0.5 * (lo + hi)
        u = q_w ** (1.0 / T)
        q = u / u.sum()
        if entropy(q) >= target:
            hi = T
        else:
            lo = T
    return hi

def kl_div(q, r):
    m = q > 0
    return float((q[m] * np.log(q[m] / r[m])).sum())

w_bad = 3.0                              # 一个会坍塌的外推强度
q_bad = tilted(w_bad)
T_cal = calibrate_T(w_bad)
q_cal = q_bad ** (1.0 / T_cal); q_cal /= q_cal.sum()
H_bad, H_cal = entropy(q_bad), entropy(q_cal)
kl_cal = kl_div(q_cal, q_bad)            # 校准相对外推目标的前向 KL 代价

# ---------- (d) 跨 seed 稳定性 ----------
n_seed = 40
collapse_thresh = 0.45 * H_teacher
H_raw_seeds, H_cal_seeds = [], []
for s in range(n_seed):
    rs = np.random.default_rng(100 + s)
    a_s = a + 0.55 * rs.normal(size=a.shape)         # seed 噪声扰动优势
    w_s = w_bad * rs.uniform(0.8, 1.4)               # 有效外推强度随 seed 波动
    q_raw = p * np.exp(w_s * a_s); q_raw /= q_raw.sum()
    H_raw_seeds.append(entropy(q_raw))
    # 校准：对该 seed 目标找温度使熵回到 H_ref
    lo, hi = 1.0, 40.0
    for _ in range(60):
        T = 0.5 * (lo + hi)
        u = q_raw ** (1.0 / T); q = u / u.sum()
        if entropy(q) >= H_ref:
            hi = T
        else:
            lo = T
    u = q_raw ** (1.0 / hi); q = u / u.sum()
    H_cal_seeds.append(entropy(q))

H_raw_seeds = np.array(H_raw_seeds); H_cal_seeds = np.array(H_cal_seeds)
collapse_raw = float(np.mean(H_raw_seeds < collapse_thresh))
collapse_cal = float(np.mean(H_cal_seeds < collapse_thresh))

# ---------- 绘图 ----------
fig, ax = plt.subplots(2, 2, figsize=(12, 8.5))

ax[0, 0].plot(ws, H_ext, lw=2, color='#d62728', label='真实生成熵 H(q_w)')
ax[0, 0].axhline(H_ref, ls='--', color='#333333', label='熵预算下界 H_ref')
ax[0, 0].axvline(ws[np.argmax(H_ext < H_ref)], ls=':', color='#9467bd', label='坍塌阈值 w')
ax[0, 0].set_xlabel('外推强度 w'); ax[0, 0].set_ylabel('生成熵')
ax[0, 0].set_title('(a) 奖励外推越强，熵越易坍塌'); ax[0, 0].legend(); ax[0, 0].grid(alpha=.3)

ax[0, 1].plot(ws, H_ext, lw=2, color='#1f77b4', label='真实熵')
ax[0, 1].plot(ws, H_recon, '--', lw=2, color='#ff7f0e', label='熵通量积分重建')
ax[0, 1].set_xlabel('外推强度 w'); ax[0, 1].set_ylabel('生成熵')
ax[0, 1].set_title(f'(b) 熵通量精确重建熵曲线 (误差 {recon_err:.4f})'); ax[0, 1].legend(); ax[0, 1].grid(alpha=.3)

ax[1, 0].bar([0, 1, 2], [H_bad, H_cal, H_teacher], color=['#d62728', '#2ca02c', '#7f7f7f'], alpha=.85)
ax[1, 0].axhline(H_ref, ls='--', color='#333333', label='熵预算')
ax[1, 0].set_xticks([0, 1, 2]); ax[1, 0].set_xticklabels(['外推目标', '校准后', '教师'])
ax[1, 0].set_ylabel('生成熵')
ax[1, 0].set_title(f'(c) 指数倾斜校准回到预算 (T={T_cal:.2f}, KL={kl_cal:.4f})')
ax[1, 0].legend(); ax[1, 0].grid(alpha=.3, axis='y')

ax[1, 1].hist(H_raw_seeds, bins=14, alpha=.6, color='#d62728', label=f'未校准 (坍塌 {collapse_raw:.0%})')
ax[1, 1].hist(H_cal_seeds, bins=14, alpha=.6, color='#2ca02c', label=f'校准后 (坍塌 {collapse_cal:.0%})')
ax[1, 1].axvline(collapse_thresh, ls=':', color='#333333', label='坍塌线')
ax[1, 1].set_xlabel('生成熵'); ax[1, 1].set_ylabel('seed 数')
ax[1, 1].set_title('(d) 跨 seed：校准消除熵坍塌'); ax[1, 1].legend(); ax[1, 1].grid(alpha=.3)

plt.tight_layout()
out = os.path.join(HERE, 'fig_06_06_ecos_entropy_calibration.png')
plt.savefig(out, dpi=120, bbox_inches='tight')
print(f'[OK] 图已保存: {out}')

# ---------- 断言 ----------
assert H_ext[-1] < H_ext[0], '外推应降低熵'
assert flux_err < 1e-3, '熵通量解析式应与数值差分吻合'
assert recon_err < 0.02, '熵通量积分应能重建熵曲线'
assert H_cal >= H_ref - 1e-6, '校准后熵不应低于预算'
assert kl_cal < 0.5, '校准的前向 KL 代价应较小'
assert collapse_raw > 0.15, '未校准应有显著坍塌率'
assert collapse_cal == 0.0, '校准后坍塌率应归零'
assert np.std(H_cal_seeds) < np.std(H_raw_seeds), '校准应降低跨 seed 方差'
print(f'[OK] 熵坍塌: H {H_ext[0]:.3f}->{H_ext[-1]:.3f}; 通量误差 {flux_err:.2e}, 重建误差 {recon_err:.2e}')
print(f'[OK] 校准: H {H_bad:.3f}->{H_cal:.3f} (预算 {H_ref:.3f}), T={T_cal:.2f}, KL={kl_cal:.4f}')
print(f'[OK] 跨 seed 坍塌率 {collapse_raw:.0%}->{collapse_cal:.0%}, 标准差 {np.std(H_raw_seeds):.3f}->{np.std(H_cal_seeds):.3f}')
