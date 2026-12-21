"""验证 crepes 共形预测的数学核心：可交换性 ⇒ 秩均匀 ⇒ 有限样本覆盖保证。

共形预测不假设分布族，只用样本的可交换性（exchangeability，比 i.i.d. 更弱）。
一致性分数 s_i = s(x_i, y_i)，新样本 p 值
    p = (1 + #{i: s_i >= s_new}) / (n + 1)
由秩的均匀性，P(p <= alpha) <= alpha，于是接受集 C(x) = {y: p(y) > alpha}
满足边际覆盖 P(Y_new in C(X_new)) >= 1 - alpha —— 纯组合论、无分布假设、无渐近近似。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(11)


def gen_data(n, rng, shift=0.0, hetero=False):
    x = rng.uniform(0, 2 * np.pi, n)
    noise = 0.1 + 0.6 * (x > np.pi) if hetero else 0.3
    y = 2 * np.sin(x) + shift + rng.normal(0, noise, n)
    return x, y


def fit_predict(xtr, ytr, xt):
    Phi = lambda z: np.stack([np.ones_like(z), np.sin(z), np.cos(z)], axis=-1)
    beta = np.linalg.lstsq(Phi(xtr), ytr, rcond=None)[0]
    return Phi(xt) @ beta


alpha = 0.1
n_cal = 200
k = min(n_cal, int(np.ceil((n_cal + 1) * (1 - alpha))))

# ---- 1. 边际覆盖：E[coverage] >= 1-alpha ----
n_test = 1000
n_rep = 200
covers, widths = [], []
for rep in range(n_rep):
    xtr, ytr = gen_data(80, rng)
    xc, yc = gen_data(n_cal, rng)
    xt, yt = gen_data(n_test, rng)
    s_cal = np.abs(yc - fit_predict(xtr, ytr, xc))
    pred_t = fit_predict(xtr, ytr, xt)
    s_t = np.abs(yt - pred_t)
    q = np.sort(s_cal)[k - 1]
    covers.append(np.mean(s_t <= q))
    widths.append(2 * q)
covers = np.array(covers)
print("=== 1. 边际覆盖保证 ===")
print(f"标称 1-alpha={1-alpha:.2f}, 平均经验覆盖={covers.mean():.4f}, 覆盖标准差={covers.std():.4f}")
print(f"平均区间宽度={np.mean(widths):.4f}")

# ---- 2. 秩均匀性：p 值在 [0,1] 均匀 ----
n = 199
n_rep2 = 3000
ranks = np.empty(n_rep2)
for rep in range(n_rep2):
    xtr, ytr = gen_data(80, rng)
    xs, ys = gen_data(n + 1, rng)
    s = np.abs(ys - fit_predict(xtr, ytr, xs))
    ranks[rep] = 1 + np.sum(s[:-1] >= s[-1])
pvals = ranks / (n + 1)
obs, _ = np.histogram(pvals, bins=np.linspace(0, 1, 11))
exp = np.full(10, n_rep2 / 10)
chi2 = np.sum((obs - exp) ** 2 / exp)
print("=== 2. 秩均匀性 ===")
print(f"p 值 10 桶计数={obs.tolist()}, 期望每桶={n_rep2/10:.0f}")
print(f"卡方统计量={chi2:.2f} (df=9, 95%临界≈16.92)")
print(f"P(p<=0.1)={np.mean(pvals <= 0.1):.4f} (应≈0.10)")

# ---- 3. Mondrian 分组条件覆盖 ----
n_rep3 = 200
cov_global = np.zeros((n_rep3, 2))
cov_mond = np.zeros((n_rep3, 2))
for rep in range(n_rep3):
    xtr, ytr = gen_data(80, rng)
    xc, yc = gen_data(n_cal, rng, hetero=True)
    xt, yt = gen_data(600, rng, hetero=True)
    s_cal = np.abs(yc - fit_predict(xtr, ytr, xc))
    s_t = np.abs(yt - fit_predict(xtr, ytr, xt))
    qg = np.sort(s_cal)[k - 1]
    gmask_c = xc < np.pi
    gmask_t = xt < np.pi
    for gi in range(2):
        cov_global[rep, gi] = np.mean(s_t[gmask_t == (gi == 0)] <= qg)
        sc = s_cal[gmask_c == (gi == 0)]
        kk = min(len(sc), int(np.ceil((len(sc) + 1) * (1 - alpha))))
        qm = np.sort(sc)[kk - 1]
        cov_mond[rep, gi] = np.mean(s_t[gmask_t == (gi == 0)] <= qm)
print("=== 3. Mondrian 条件覆盖 ===")
for gi, name in enumerate(["低噪声组 x<pi", "高噪声组 x>pi"]):
    print(f"{name}: 全局 {cov_global[:, gi].mean():.3f}, Mondrian {cov_mond[:, gi].mean():.3f} (标称{1-alpha:.2f})")

# ---- 4. 共形鞅/序列检验检测漂移 ----
n_stream = 200
xtr, ytr = gen_data(100, rng)
xc, yc = gen_data(n_cal, rng)
s_cal = np.abs(yc - fit_predict(xtr, ytr, xc))


def stream_p(shift):
    xs, ys = gen_data(n_stream, rng, shift=shift)
    s = np.abs(ys - fit_predict(xtr, ytr, xs))
    return np.array([np.mean(s_cal >= si) for si in s])


p_none = stream_p(0.0)
p_shift = stream_p(3.0)
# log M_t = sum(1 + log p_t)：均匀 p 下期望为 0（鞅），漂移时系统性偏离
logM_none = np.cumsum(1 + np.log(np.clip(p_none, 1e-3, 1)))
logM_shift = np.cumsum(1 + np.log(np.clip(p_shift, 1e-3, 1)))
print("=== 4. 漂移检测 ===")
print(f"无漂移 mean(p)={p_none.mean():.3f}, 有漂移 mean(p)={p_shift.mean():.3f}")
print(f"末点 logM: 无漂移 {logM_none[-1]:.2f}, 有漂移 {logM_shift[-1]:.2f}")

# ---- 可视化 ----
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
ax = axes[0, 0]
xtr, ytr = gen_data(80, rng); xc, yc = gen_data(n_cal, rng)
xx = np.linspace(0, 2 * np.pi, 300)
q = np.sort(np.abs(yc - fit_predict(xtr, ytr, xc)))[k - 1]
ax.plot(xx, 2 * np.sin(xx), 'k-', lw=2, label='真函数')
ax.plot(xx, 2 * np.sin(xx) + q, 'r--', lw=1, label='共形上界')
ax.plot(xx, 2 * np.sin(xx) - q, 'r--', lw=1, label='共形下界')
ax.scatter(xc, yc, s=8, alpha=0.4, label='校准点')
ax.set_title(f'(a) 共形预测带 (alpha={alpha})'); ax.legend(fontsize=8); ax.grid(alpha=0.3)

ax = axes[0, 1]
ax.bar(np.arange(10), obs, width=0.9, color='tab:blue', alpha=0.8)
ax.axhline(n_rep2 / 10, color='r', ls='--', label='均匀期望')
ax.set_title(f'(b) p 值均匀性 (chi2={chi2:.1f})'); ax.legend(fontsize=8); ax.grid(alpha=0.3, axis='y')

ax = axes[1, 0]
w = 0.35; idx = np.arange(2)
ax.bar(idx - w / 2, cov_global.mean(axis=0), w, label='全局共形')
ax.bar(idx + w / 2, cov_mond.mean(axis=0), w, label='Mondrian')
ax.axhline(1 - alpha, color='k', ls='--', label='标称覆盖')
ax.set_xticks(idx); ax.set_xticklabels(['低噪声', '高噪声'])
ax.set_title('(c) 条件覆盖：Mondrian 修正'); ax.legend(fontsize=8); ax.grid(alpha=0.3, axis='y')

ax = axes[1, 1]
ax.plot(logM_none, label='无漂移'); ax.plot(logM_shift, label='分布漂移', color='tab:red')
ax.axhline(0, color='k', ls=':')
ax.set_title('(d) 共形鞅检测漂移'); ax.legend(fontsize=8); ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'fig_01_12_conformal_crepes.png'), dpi=130, bbox_inches='tight')
print("配图已保存")
