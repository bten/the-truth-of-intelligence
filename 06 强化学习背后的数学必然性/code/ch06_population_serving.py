"""6.14 二次目标下的高斯扰动估计和锚定更新。一般情形估计平滑目标的梯度，样本标准化会改变尺度。
https://bair.berkeley.edu/blog/2026/12/21/population-serving/"""
import os

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

matplotlib.use("Agg")


def get_chinese_font():
    for name in ["SimHei", "Microsoft YaHei", "SimSun", "Noto Sans CJK SC"]:
        try:
            fp = fm.FontProperties(family=name)
            if os.path.exists(fm.findfont(fp, fallback_to_default=False)):
                return fp
        except Exception:
            pass
    for path in ["C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/msyh.ttc"]:
        if os.path.exists(path):
            return fm.FontProperties(fname=path)
    return fm.FontProperties(family="DejaVu Sans")


cn = get_chinese_font()
plt.rcParams["font.family"] = ["DejaVu Sans", cn.get_name()]
plt.rcParams["axes.unicode_minus"] = False

rng = np.random.default_rng(261221)
OUT = os.path.dirname(os.path.abspath(__file__))

# ---- 二次目标 f(θ) = 0.5 θ^T A θ（各向异性）， ∇f = Aθ ----
d = 8
A = np.diag(np.linspace(1.0, 8.0, d))
theta = rng.standard_normal(d)
grad = A @ theta
SIGMA = 0.05


def es_estimate(theta, sigma, N, reward_noise=0.0):
    """种群 N 个扰动；返回 (原始 ES 估计, z-score 后的估计, 奖励)"""
    eps = rng.standard_normal((N, d))
    th = theta[None, :] + sigma * eps
    r = 0.5 * np.einsum("ij,jk,ik->i", th, A, th)
    if reward_noise > 0:
        r = r + rng.normal(0.0, reward_noise, N)     # data luck：与 ε 独立
    est_raw = (r[:, None] * eps).mean(axis=0) / sigma
    Z = (r - r.mean()) / (r.std() + 1e-12)
    est_z = (Z[:, None] * eps).mean(axis=0) / sigma
    return est_raw, est_z, r


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


# ---- [1] 单次估计：与解析梯度同向 ----
raw, z, _ = es_estimate(theta, SIGMA, 20000)
print("[1] N=20000: cos(raw, grad)=%.5f  cos(zscore, grad)=%.5f"
      % (cos(raw, grad), cos(z, grad)))
print("    ||raw-grad||/||grad|| = %.4f" % (np.linalg.norm(raw - grad) / np.linalg.norm(grad)))

# z-score 与仿射奖励变换不变性：r' = 3r + 100 → Z 完全相同
eps = rng.standard_normal((500, d))
th = theta[None, :] + SIGMA * eps
r = 0.5 * np.einsum("ij,jk,ik->i", th, A, th)
Z1 = (r - r.mean()) / r.std()
r2 = 3.0 * r + 100.0
Z2 = (r2 - r2.mean()) / r2.std()
print("[1] z-score 对仿射变换 r→3r+100 的最大差 = %.2e" % np.max(np.abs(Z1 - Z2)))
assert np.max(np.abs(Z1 - Z2)) < 1e-10

# ---- [2][3] 方向余弦 vs 种群大小 N（同质 / 异构 data luck）----
Ns = [2, 4, 8, 16, 32, 64, 128, 256, 512]
reps = 120
taus = {"同质 (τ=0)": 0.0, "异构 τ=1": 1.0, "异构 τ=4": 4.0}
acc = {k: [] for k in taus}
for N in Ns:
    for name, tau in taus.items():
        vals = []
        for _ in range(reps):
            _, zz, _ = es_estimate(theta, SIGMA, N, reward_noise=tau)
            vals.append(cos(zz, grad))
        acc[name].append(np.mean(vals))
    print("[2] N=%3d  cos: " % N + "  ".join("%s=%.3f" % (k, v[-1]) for k, v in acc.items()))

# ---- [4] AWD：旧任务最优在锚点 θ0=0，新任务把参数拉向 1 ----
theta0 = 0.0
a_new = 1.0
eta = 0.002
lam = 0.005
T = 4000


def run_awd(lam, eta=eta, T=T):
    th = theta0
    olds, news = [], []
    for _ in range(T):
        g = th - a_new                       # 新任务二次损失的梯度
        th = th - eta * g
        if lam > 0:
            th = (1 - lam) * th + lam * theta0
        olds.append(0.5 * (th - theta0) ** 2)
        news.append(0.5 * (th - a_new) ** 2)
    return np.array(olds), np.array(news)


old_no, new_no = run_awd(0.0)
old_awd, new_awd = run_awd(lam)
print("[4] 无 AWD: 旧任务损失 %.4f → %.4f (归一化损失 %.0f%%)"
      % (old_no[0], old_no[-1], 100 * old_no[-1] / 0.5))
print("[4] AWD λ=0.005: 旧任务损失 %.4f → %.4f (归一化损失 %.1f%%)，新任务损失 %.4f"
      % (old_awd[0], old_awd[-1], 100 * old_awd[-1] / 0.5, new_awd[-1]))
print("[4] 旧任务损失比 ×%.1f" % (old_no[-1] / old_awd[-1]))
print("[4] 理论稳态 θ* = (1-λ)η / (λ+(1-λ)η) = %.4f，模拟 %.4f"
      % ((1 - lam) * eta / (lam + (1 - lam) * eta), np.sqrt(2 * old_awd[-1])))

# 扫 λ：旧任务稳态损失（遗忘）与新任务稳态损失（可塑性）
lams = np.array([0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05])
old_ss, new_ss = [], []
for lm in lams:
    o, n = run_awd(lm, T=8000)
    old_ss.append(o[-1])
    new_ss.append(n[-1])
old_ss, new_ss = np.array(old_ss), np.array(new_ss)
th_star = (1 - lams) * eta / (lams + (1 - lams) * eta)
old_theory = 0.5 * th_star ** 2
print("[4] λ 扫描：旧任务损失 模拟/理论 最大差 = %.2e"
      % np.max(np.abs(old_ss - old_theory)))

# ---- 画图 ----
fig, axes = plt.subplots(2, 2, figsize=(12.5, 9))

ax = axes[0, 0]
for name, vals in acc.items():
    ax.plot(Ns, vals, "o-", label=name)
ax.axhline(1.0, ls=":", color="grey")
ax.set_xscale("log", base=2)
ax.set_xlabel("种群大小 N")
ax.set_ylabel("方向余弦 cos(估计, 真梯度)")
ax.set_title("零阶梯度估计精度：不同种群规模下的平均余弦\n（独立加性奖励噪声）")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[0, 1]
tau_arr = np.array([0.0, 0.5, 1.0, 2.0, 4.0, 8.0])
# 奖励标准差（无噪声时）
th_s = theta[None, :] + SIGMA * rng.standard_normal((20000, d))
fstd = float(np.std(0.5 * np.einsum("ij,jk,ik->i", th_s, A, th_s)))
infl = 1.0 + tau_arr ** 2 / fstd ** 2
ax.plot(tau_arr, infl, "o-", color="#c0392b")
ax.set_xlabel("data luck 标准差 τ")
ax.set_ylabel("奖励方差比 1 + τ^2/Var(f)")
ax.set_title("独立加性噪声（奖励标准差 %.2f）" % fstd)
ax.grid(alpha=0.3)

ax = axes[1, 0]
steps = np.arange(T)
ax.plot(steps, old_no, label="无锚定：旧任务损失", color="#7f8c8d")
ax.plot(steps, old_awd, label="AWD λ=0.005：旧任务损失", color="#27ae60")
ax.plot(steps, new_awd, ls="--", label="AWD：新任务损失", color="#2980b9")
ax.set_xlabel("服务/更新步数")
ax.set_ylabel("二次损失")
ax.set_title("锚定权重衰减：新旧目标之间的折中")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1, 1]
ax.plot(lams, old_ss, "o-", color="#27ae60", label="旧任务损失（模拟）")
ax.plot(lams, old_theory, "x--", color="k", label="旧任务损失（理论 θ*^2/2）")
ax.plot(lams, new_ss, "s-", color="#2980b9", label="新任务损失（模拟）")
ax.set_xscale("log")
ax.set_xlabel("锚定系数 λ")
ax.set_ylabel("稳态损失")
ax.set_title("锚定强度 λ：遗忘与可塑性的权衡")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

plt.tight_layout()
out = os.path.join(OUT, "fig_06_06_population_serving.png")
plt.savefig(out, dpi=130, bbox_inches="tight")
print("[OK] 图已保存：", os.path.basename(out))

assert cos(z, grad) > 0.99
assert acc["同质 (τ=0)"][-1] > acc["同质 (τ=0)"][0] + 0.02
assert old_no[-1] / old_awd[-1] > 5.0
