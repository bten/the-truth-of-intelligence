# -*- coding: utf-8 -*-
"""
利用CUR分解加速交互式相似度模型的检索
  - 交互式打分矩阵 S(q,k) 无法缓存，每次检索 O(|K|)；
  - 取代表集 U⊂K、V⊂Q，做 S ≈ F (F∩H)^† H，把 O(|K|) 降为 O(|U|)；
  - 比较杠杆分数选代表与随机选代表的 recall@10 与相对误差。

参考：苏剑林《利用CUR分解加速交互式相似度模型的检索》
      https://spaces.ac.cn/archives/9336

运行：python ch18_cur_retrieval.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(5)
nq, nk, d = 180, 240, 12
Q = rng.normal(size=(nq, d))
K = rng.normal(size=(nk, d))
Q /= np.linalg.norm(Q, axis=1, keepdims=True)
K /= np.linalg.norm(K, axis=1, keepdims=True)

# 交互式打分矩阵：奇异值缓慢衰减的低秩部分 + 少量噪声
r_true = 8
Uf, _ = np.linalg.qr(rng.normal(size=(nq, r_true)))
Vf, _ = np.linalg.qr(rng.normal(size=(nk, r_true)))
sig = 1.0 / np.arange(1, r_true + 1) ** 1.2
S = (Uf * sig) @ Vf.T + 1e-5 * rng.normal(size=(nq, nk))

Uq, sv, Vt = np.linalg.svd(S, full_matrices=False)
eff_rank = float(sv.sum() ** 2 / np.sum(sv ** 2))
print("打分矩阵规模 %d x %d，有效秩（参与比）= %.3f" % (nq, nk, eff_rank))
print("前 6 个奇异值：", np.round(sv[:6], 4))


def recall_at_10(A, truth):
    """近似矩阵 A 与精确矩阵在 top-10 上的平均重合率。"""
    hit = 0
    for i in range(nq):
        a = np.argpartition(-A[i], 10)[:10]
        t = np.argpartition(-truth[i], 10)[:10]
        hit += len(np.intersect1d(a, t))
    return hit / (10.0 * nq)


def cur(r, mode="leverage"):
    """用 r 个代表查询与 r 个代表文档做 CUR 近似。"""
    if mode == "leverage":
        rr = min(r, r_true)                    # 只按有效秩内的方向计算杠杆分数
        col_lev = (Vt[:rr].T ** 2).sum(axis=1)
        row_lev = (Uq[:, :rr] ** 2).sum(axis=1)
        U = np.argsort(col_lev)[-r:]
        V = np.argsort(row_lev)[-r:]
    else:
        U = rng.choice(nk, r, replace=False)
        V = rng.choice(nq, r, replace=False)
    F = S[:, U]
    H = S[V, :]
    core = S[np.ix_(V, U)]
    A = F @ np.linalg.pinv(core) @ H
    return A, U, V


exact = recall_at_10(S, S)
rs = np.array([2, 3, 4, 6, 8])
lev_rec, rnd_rec = [], []
lev_err, rnd_err = [], []
for r in rs:
    A1, _, _ = cur(r, "leverage")
    lev_rec.append(recall_at_10(A1, S))
    lev_err.append(np.linalg.norm(A1 - S) / np.linalg.norm(S))
    recs, errs = [], []
    for _ in range(5):                     # 随机选代表取 5 次平均
        A2, _, _ = cur(r, "random")
        recs.append(recall_at_10(A2, S))
        errs.append(np.linalg.norm(A2 - S) / np.linalg.norm(S))
    rnd_rec.append(np.mean(recs))
    rnd_err.append(np.mean(errs))

print("\n精确检索的 recall@10 = %.4f" % exact)
print(" r   杠杆recall  随机recall  杠杆误差   随机误差")
for r, a, b, c, e in zip(rs, lev_rec, rnd_rec, lev_err, rnd_err):
    print("%2d   %.4f     %.4f     %.6f   %.6f" % (r, a, b, c, e))

r0 = 8
A0, U0, V0 = cur(r0, "leverage")
print("\nr=%d 时只算 %d/%d = %.1f%% 的文档打分，相对误差 %.6f"
      % (r0, r0, nk, 100.0 * r0 / nk, lev_err[rs.tolist().index(r0)]))
print("代表文档编号（前 8 个）：", np.sort(U0)[:8].tolist())
print("代表查询编号（前 8 个）：", np.sort(V0)[:8].tolist())

# 排序相关性：近似分数与精确分数的 Spearman
ra = np.argsort(np.argsort(A0.ravel())).astype(float)
rb = np.argsort(np.argsort(S.ravel())).astype(float)
print("全矩阵打分的 Spearman 相关 = %.6f" % np.corrcoef(ra, rb)[0, 1])

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
axes[0].plot(rs, lev_rec, 'b-o', label='杠杆分数选代表')
axes[0].plot(rs, rnd_rec, 'r--o', label='随机选代表')
axes[0].set_xlabel('代表数量 r（|U|=|V|）')
axes[0].set_ylabel('recall@10')
axes[0].set_title('近似检索的召回率')
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(rs, lev_err, 'b-o', label='杠杆分数')
axes[1].plot(rs, rnd_err, 'r--o', label='随机')
axes[1].set_xlabel('代表数量 r')
axes[1].set_ylabel('相对 Frobenius 误差')
axes[1].set_title('CUR 近似误差')
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('fig_04_18_cur_retrieval.png', dpi=150, bbox_inches='tight')
print("\n图片已保存：fig_04_18_cur_retrieval.png")
