"""划分一个更接近测试集的验证集：判别器学到的到底是什么。

把训练集标 0、测试集（无标签）标 1 训练判别器 D(x)，其最优解只依赖密度比：

    D(x) = q(x) / (p(x) + q(x))     =>     q(x)/p(x) = D(x)/(1-D(x))

于是 (1) 重要性加权把训练集上的经验风险改写成测试集风险的无偏估计；
(2) 判别器在阈值 1/2 处的 TPR-FPR 恰好等于两个分布的全变差，从而给出
    不需要测试集标签的风险偏差上界：|R_Q - R_P| <= TV * max|l|。
等协方差高斯下 TV = 2*Phi(delta/2)-1（delta 为马氏距离），本脚本据此核对。

注意 AUC 与 TV 的关系是比较而非相等：ROC 曲线为凹，故 AUC >= (1+TV)/2，
等号只在评分退化成单一阈值时成立。
"""

import math

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)

DIM = 2
N = 4000
MU_P = np.zeros(DIM)
MU_Q = np.array([0.8, 0.0])          # 均值平移 delta = 0.8


def sample_p(n):
    return rng.normal(MU_P, 1.0, size=(n, DIM))


def sample_q(n):
    return rng.normal(MU_Q, 1.0, size=(n, DIM))


def fit_logreg(x, y, lr=0.5, iters=4000):
    """带均衡采样的二分类判别器（无正则，纯梯度下降）。"""
    w = np.zeros(x.shape[1])
    b = 0.0
    n = len(y)
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(x @ w + b)))
        g = p - y
        w -= lr * (x.T @ g) / n
        b -= lr * g.mean()
    return w, b


def phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def auc_rank(sp, sq):
    """P(score_q > score_p) + 0.5 P(score_q = score_p)，无并列时即 Mann-Whitney。"""
    sp_sorted = np.sort(sp)
    lo = np.searchsorted(sp_sorted, sq, side="left")
    hi = np.searchsorted(sp_sorted, sq, side="right")
    return (lo.sum() + 0.5 * (hi - lo).sum()) / (len(sp) * len(sq))


# ---------- 1. 判别器：D(x) = q/(p+q) ----------
xp_fit, xq_fit = sample_p(N), sample_q(N)
x_fit = np.vstack([xp_fit, xq_fit])
y_fit = np.r_[np.zeros(N), np.ones(N)]
w, b = fit_logreg(x_fit, y_fit)

xp, xq = sample_p(N), sample_q(N)
sp = 1.0 / (1.0 + np.exp(-(xp @ w + b)))
sq = 1.0 / (1.0 + np.exp(-(xq @ w + b)))
auc = auc_rank(sp, sq)
tpr = (sq > 0.5).mean()
fpr = (sp > 0.5).mean()
print(f"AUC = {auc:.4f}   TPR = {tpr:.4f}   FPR = {fpr:.4f}   TPR-FPR = {tpr-fpr:.4f}")

# 马氏距离与等协方差高斯的解析 TV（用样本均值/合并协方差估计）
cov_p, cov_q = np.cov(xp.T), np.cov(xq.T)
cov_pool = 0.5 * (cov_p + cov_q)
dlt = float(np.sqrt((xq.mean(0) - xp.mean(0)) @ np.linalg.solve(cov_pool,
                                                               xq.mean(0) - xp.mean(0))))
tv = 2 * phi(dlt / 2.0) - 1.0
print(f"delta_hat = {dlt:.4f}   TV = 2*Phi(delta/2)-1 = {tv:.4f}   "
      f"(1+TV)/2 = {0.5*(1+tv):.4f}   AUC >= (1+TV)/2 ? {auc >= 0.5*(1+tv)}")

# ---------- 2. 重要性权重与有效样本量 ----------
wt = sp / (1.0 - sp)
ess = wt.sum() ** 2 / (wt ** 2).sum()
print(f"weights: mean = {wt.mean():.4f}, max = {wt.max():.2f}, "
      f"ESS/N = {ess/N:.4f}, theory exp(-delta^2) = {math.exp(-dlt**2):.4f}")

# ---------- 3. 用判别器权重把训练集风险改成测试集风险 ----------
# 任务：y = 1[x0 > 0.4]；手头模型 h(x) = 1[x0 > 1.0]（平移后区域误差不同）
def target(x):
    return (x[:, 0] > 0.4).astype(float)


def model(x):
    return (x[:, 0] > 1.0).astype(float)


def risk(x, wts=None):
    l = (model(x) != target(x)).astype(float)
    if wts is None:
        return l.mean()
    return float((wts * l).sum() / wts.sum())


r_q = risk(sample_q(400000))
r_p = risk(sample_p(400000))
print(f"true risk: R_Q = {r_q:.4f}, R_P = {r_p:.4f}, gap = {abs(r_q-r_p):.4f}, "
      f"bound TV = {tv:.4f}")

# 重复实验：每次 400 个带标签训练样本，三种验证集估计
n_est = 400
reps = 300
est = {"raw": [], "weighted": [], "resampled": []}
for _ in range(reps):
    xb = sample_p(n_est)
    sb = 1.0 / (1.0 + np.exp(-(xb @ w + b)))
    wb = np.clip(sb / (1.0 - sb), 1e-8, None)
    est["raw"].append(risk(xb))
    est["weighted"].append(risk(xb, wb))
    p_norm = wb / wb.sum()
    idx = rng.choice(n_est, size=n_est, replace=True, p=p_norm)
    est["resampled"].append(risk(xb[idx]))
for k, v in est.items():
    v = np.asarray(v)
    print(f"{k:9s}: bias = {v.mean()-r_q:+.4f}   std = {v.std():.4f}   "
          f"MAE = {np.abs(v-r_q).mean():.4f}")

# ---------- 4. 验证集本身的分布距离 ----------
xp_pool = sample_p(4000)
s_pool = 1.0 / (1.0 + np.exp(-(xp_pool @ w + b)))
w_pool = s_pool / (1.0 - s_pool)
p_norm = w_pool / w_pool.sum()
x_val = xp_pool[rng.choice(len(xp_pool), size=2000, replace=True, p=p_norm)]


def twin_tv(x1, x2):
    cp, cq = np.cov(x1.T), np.cov(x2.T)
    cp_pool = 0.5 * (cp + cq)
    d = np.sqrt((x2.mean(0) - x1.mean(0)) @ np.linalg.solve(cp_pool,
                                                            x2.mean(0) - x1.mean(0)))
    return 2 * phi(d / 2.0) - 1.0


print(f"TV(random half of train, Q) = {twin_tv(xp_pool[:2000], xq):.4f}")
print(f"TV(resampled val, Q)        = {twin_tv(x_val, xq):.4f}")

# ---------- 作图 ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

ax = axes[0]
ax.scatter(xp[:1500, 0], xp[:1500, 1], s=4, alpha=0.25, label="train P")
ax.scatter(xq[:1500, 0], xq[:1500, 1], s=4, alpha=0.25, label="test Q")
gx = np.linspace(-3.5, 4.5, 300)
ax.plot(gx, -(w[0] * gx + b) / w[1], "k--", lw=1.5, label="D(x)=1/2")
ax.set_title("P vs Q and the discriminator boundary")
ax.legend(fontsize=8, markerscale=3)
ax.set_xlim(-3.5, 4.5)
ax.set_ylim(-4.0, 4.0)
ax.grid(alpha=0.3)

ax = axes[1]
vals = [tv, tpr - fpr, 2 * auc - 1]
names = ["TV (delta)", "TPR-FPR", "2AUC-1"]
bars = ax.bar(names, vals, color=["tab:blue", "tab:orange", "tab:green"])
for bb, v in zip(bars, vals):
    ax.text(bb.get_x() + bb.get_width() / 2, v + 0.01, f"{v:.4f}",
            ha="center", fontsize=9)
ax.set_ylim(0, 1.05)
ax.set_title("TV estimators")
ax.grid(alpha=0.3, axis="y")

ax = axes[2]
keys = ["raw", "weighted", "resampled"]
mae = [np.abs(np.asarray(est[k]) - r_q).mean() for k in keys]
std = [np.asarray(est[k]).std() for k in keys]
ax.bar(keys, mae, yerr=std, capsize=6, color=["tab:gray", "tab:red", "tab:purple"])
ax.set_ylabel("|risk estimate - R_Q|")
ax.set_title(f"validation risk error (n={n_est})")
ax.grid(alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig("fig_04_04_validation_density_ratio.png", dpi=150, bbox_inches="tight")
print("saved fig_04_04_validation_density_ratio.png")
