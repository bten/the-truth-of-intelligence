"""验证 nonconformist 的核心：共形预测的有效性来自秩的组合性质，与不一致函数形式无关。

Vovk 原始共形框架：对任意不一致性度量 A(x, y)（把样本映射为"有多反常"的分数），
只要数据可交换，一致性水平 p = (1 + #{i: A_i >= A_new})/(n+1) 就在 {1/(n+1),...,1} 上均匀。
于是接受集 {y: p(y) > alpha} 的覆盖 >= 1-alpha —— **对任意 A 都成立**，这解释了
为何共形预测能"包装任意模型、任意不一致度量"而保留覆盖保证。

本脚本验证：三种截然不同的不一致函数（绝对残差 / 归一化残差 / 平方残差），
蒙特卡洛经验覆盖都贴合 1-alpha，且各自的 p 值分布均匀。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(17)


def gen_data(n, rng):
    x = rng.uniform(-2, 2, n)
    y = x ** 3 / 8 + rng.normal(0, 0.5, n)
    return x, y


def fit_predict(xtr, ytr, xt):
    # 3 次多项式最小二乘
    F = lambda z: np.stack([np.ones_like(z), z, z ** 2, z ** 3], axis=-1)
    beta = np.linalg.lstsq(F(xtr), ytr, rcond=None)[0]
    return F(xt) @ beta


# 三种不一致函数：把残差 r=y-ŷ 映射为"反常度"
def nonconformity(r, pred, kind):
    if kind == '绝对残差':
        return np.abs(r)
    if kind == '归一化残差':
        return np.abs(r) / (1.0 + np.abs(pred))
    if kind == '平方残差':
        return r ** 2


alpha = 0.1
n_cal = 300
kinds = ['绝对残差', '归一化残差', '平方残差']
n_rep = 300

cover = {k: [] for k in kinds}
print("=== 任意不一致函数下的边际覆盖（有效性不依赖 A 的形式）===")
for kind in kinds:
    for rep in range(n_rep):
        xtr, ytr = gen_data(60, rng)
        xc, yc = gen_data(n_cal, rng)
        xt, yt = gen_data(400, rng)
        s_cal = nonconformity(yc - fit_predict(xtr, ytr, xc), fit_predict(xtr, ytr, xc), kind)
        # 构造测试点预测集：对候选网格 y，算 p 值，取 p>alpha 的候选覆盖
        ygrid = np.linspace(-4, 4, 61)
        pred_t = fit_predict(xtr, ytr, xt)
        q = np.sort(s_cal)[min(n_cal, int(np.ceil((n_cal + 1) * (1 - alpha)))) - 1]
        # split conformal  Interval: ŷ ± q 对绝对类；平方类阈值开方
        if kind == '绝对残差':
            lo, hi = pred_t - q, pred_t + q
        elif kind == '平方残差':
            lo, hi = pred_t - np.sqrt(q), pred_t + np.sqrt(q)
        else:  # 归一化残差 |y-pred|/(1+|pred|) <= q  ⟹  |y-pred| <= q(1+|pred|)
            radius = q * (1.0 + np.abs(pred_t))
            lo, hi = pred_t - radius, pred_t + radius
        cover[kind].append(np.mean((yt >= lo) & (yt <= hi)))
    print(f"{kind:8s}: 平均覆盖 {np.mean(cover[kind]):.4f} (标称 {1-alpha:.2f}), "
          f"覆盖标准差 {np.std(cover[kind]):.4f}")

# p 值均匀性：以绝对残差为例，收集新样本的 p 值
n = 199
n_rep2 = 3000
pvals = np.empty(n_rep2)
for rep in range(n_rep2):
    xtr, ytr = gen_data(60, rng)
    xs, ys = gen_data(n + 1, rng)
    pred = fit_predict(xtr, ytr, xs)
    s = np.abs(ys - pred)
    rank = 1 + np.sum(s[:-1] >= s[-1])
    pvals[rep] = rank / (n + 1)
print("\n=== p 值均匀性（秩性质的直接体现）===")
obs, _ = np.histogram(pvals, bins=np.linspace(0, 1, 11))
exp = np.full(10, n_rep2 / 10)
chi2 = np.sum((obs - exp) ** 2 / exp)
print(f"10 桶计数={obs.tolist()}, 卡方={chi2:.2f} (df=9)")
print(f"P(p<=0.1)={np.mean(pvals <= 0.1):.4f} (理论 0.10)")

# ---- 可视化 ----
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
ax = axes[0]
vals = [np.mean(cover[k]) for k in kinds]
errs = [np.std(cover[k]) for k in kinds]
ax.bar(range(len(kinds)), vals, yerr=errs, capsize=5, color=['tab:blue', 'tab:orange', 'tab:green'], alpha=0.85)
ax.axhline(1 - alpha, color='r', ls='--', label=f'标称 {1-alpha:.2f}')
ax.set_xticks(range(len(kinds))); ax.set_xticklabels(kinds)
ax.set_ylabel('经验覆盖率'); ax.set_title('(a) 有效性对不一致函数形式无关'); ax.legend(fontsize=9); ax.grid(alpha=0.3, axis='y')

ax = axes[1]
ax.bar(np.arange(10), obs, width=0.9, color='tab:purple', alpha=0.8)
ax.axhline(n_rep2 / 10, color='r', ls='--', label='均匀期望')
ax.set_xlabel('p 值分桶'); ax.set_ylabel('计数'); ax.set_title(f'(b) 一致性水平 p 均匀 (chi2={chi2:.1f})'); ax.legend(fontsize=9); ax.grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'fig_01_12_nonconformist_rank.png'), dpi=130, bbox_inches='tight')
print("配图已保存")
