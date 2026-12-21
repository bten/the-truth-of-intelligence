# -*- coding: utf-8 -*-
"""
第2.7节验证代码：除了交叉熵，LM Loss 还有什么选择？

验证四件事：
1. 恰当评分规则的重构公式 S(q,i)=H(q)+(e_i-q)·∇H(q) 能精确还原交叉熵与 Brier 评分；
2. Softmax 激活下，交叉熵梯度为 q-e_i，Brier 梯度为 2(diag(q)-qq^T)(q-e_i)；
3. "自信地错"时 Brier 梯度消失，而交叉熵仍有 O(1) 梯度；
4. Entmax_α（α>1）产生稀疏分布，α→1 退化为 Softmax。
"""

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False


def softmax(z):
    z = z - np.max(z)
    e = np.exp(z)
    return e / e.sum()


def entropy_ce(p):
    return -np.sum(p * np.log(np.clip(p, 1e-300, None)))


def grad_ce(p):
    return -(np.log(np.clip(p, 1e-300, None)) + 1.0)


def entropy_brier(p):
    return 1.0 - np.sum(p ** 2)


def grad_brier(p):
    return -2.0 * p


def score_from_entropy(H, gradH, q, i):
    """S(q,i)=H(q)+(e_i-q)·∇H(q)"""
    e = np.zeros_like(q)
    e[i] = 1.0
    return H(q) + np.dot(e - q, gradH(q))


def num_grad_z(loss_fn, z, i, eps=1e-6):
    """数值计算 dS(q(z),i)/dz"""
    g = np.zeros_like(z)
    for k in range(len(z)):
        zp = z.copy()
        zm = z.copy()
        zp[k] += eps
        zm[k] -= eps
        g[k] = (loss_fn(softmax(zp), i) - loss_fn(softmax(zm), i)) / (2 * eps)
    return g


def entmax(z, alpha):
    """Entmax_alpha: q_i=[(alpha-1)/alpha*(z_i-lambda)]_+^{1/(alpha-1)}"""
    if abs(alpha - 1.0) < 1e-8:
        return softmax(z)
    beta = 1.0 / (alpha - 1.0)
    lo, hi = z.min() - 10.0, z.max() + 10.0
    for _ in range(200):
        lam = 0.5 * (lo + hi)
        q = np.maximum((alpha - 1.0) / alpha * (z - lam), 0.0) ** beta
        if q.sum() > 1.0:
            lo = lam
        else:
            hi = lam
    q = np.maximum((alpha - 1.0) / alpha * (z - lam), 0.0) ** beta
    total = q.sum()
    return q / total if total > 0 else softmax(z)


# ============================================================
# 1. 评分规则重构验证
# ============================================================
rng = np.random.default_rng(0)
n = 8
q = softmax(rng.normal(size=n))
max_err_ce, max_err_brier = 0.0, 0.0
for i in range(n):
    ce = score_from_entropy(entropy_ce, grad_ce, q, i)
    br = score_from_entropy(entropy_brier, grad_brier, q, i)
    max_err_ce = max(max_err_ce, abs(ce - (-np.log(q[i]))))
    e = np.zeros(n)
    e[i] = 1.0
    max_err_brier = max(max_err_brier, abs(br - np.sum((q - e) ** 2)))
print(f"[1] 评分重构最大误差：交叉熵 {max_err_ce:.2e}，Brier {max_err_brier:.2e}")

# ============================================================
# 2 & 3. Softmax 下的梯度与"自信地错"
# ============================================================
z = rng.normal(size=n)
q = softmax(z)
i = 0
g_ce_num = num_grad_z(lambda qq, ii: -np.log(qq[ii]), z, i)
g_br_num = num_grad_z(lambda qq, ii: np.sum((qq - np.eye(n)[ii]) ** 2), z, i)
g_ce_ana = q - np.eye(n)[i]
g_br_ana = 2.0 * (np.diag(q) - np.outer(q, q)) @ (q - np.eye(n)[i])
print(f"[2] 梯度最大误差：交叉熵 {np.abs(g_ce_num-g_ce_ana).max():.2e}，"
      f"Brier {np.abs(g_br_num-g_br_ana).max():.2e}")

gaps = np.linspace(0.0, 12.0, 120)
target = 0
grad_ce_list, grad_br_list = [], []
for gap in gaps:
    zz = np.array([0.0, gap])  # 模型越来越自信地预测类别1，而目标是类别0
    qq = softmax(zz)
    e0 = np.array([1.0, 0.0])
    grad_ce_list.append(np.linalg.norm(qq - e0))
    grad_br_list.append(np.linalg.norm(2.0 * (np.diag(qq) - np.outer(qq, qq)) @ (qq - e0)))

# ============================================================
# 4. Entmax 的稀疏性
# ============================================================
z_ent = np.array([2.0, 1.2, 0.8, 0.1, -0.5])
q_soft = softmax(z_ent)
q_ent15 = entmax(z_ent, 1.5)
q_ent20 = entmax(z_ent, 2.0)
print("[4] Softmax     :", np.round(q_soft, 4))
print("    Entmax 1.5  :", np.round(q_ent15, 4))
print("    Entmax 2.0  :", np.round(q_ent20, 4))

# ============================================================
# 绘图
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

axes[0].plot(gaps, grad_ce_list, lw=2, label="交叉熵")
axes[0].plot(gaps, grad_br_list, lw=2, label="Brier")
axes[0].set_yscale("log")
axes[0].set_xlabel("logit 间距（模型越来越自信地错）")
axes[0].set_ylabel("梯度范数（对数坐标）")
axes[0].set_title("(A) 自信地错：Brier 梯度消失，交叉熵不消失")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

x = np.arange(len(z_ent))
w = 0.26
axes[1].bar(x - w, q_soft, w, label="Softmax (α=1)")
axes[1].bar(x, q_ent15, w, label="Entmax α=1.5")
axes[1].bar(x + w, q_ent20, w, label="Entmax α=2.0 (Sparsemax)")
axes[1].set_xticks(x)
axes[1].set_xticklabels([f"z={v:.1f}" for v in z_ent])
axes[1].set_ylabel("概率")
axes[1].set_title("(B) Entmax: α>1 产生精确零分量")
axes[1].legend(fontsize=8)
axes[1].grid(True, alpha=0.3, axis="y")

alphas = np.linspace(1.05, 3.0, 120)
max_probs, num_nonzero = [], []
for a in alphas:
    qa = entmax(z_ent, a)
    max_probs.append(qa.max())
    num_nonzero.append(np.sum(qa > 1e-12))
axes[2].plot(alphas, max_probs, lw=2, color="tab:red", label="最大分量")
axes[2].set_xlabel("α")
axes[2].set_ylabel("最大分量")
axes[2].set_title("(C) α 控制稀疏程度")
axes[2].grid(True, alpha=0.3)
ax2 = axes[2].twinx()
ax2.step(alphas, num_nonzero, color="tab:blue", alpha=0.6, label="非零分量数")
ax2.set_ylabel("非零分量数")
lines1, labels1 = axes[2].get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
axes[2].legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=8)

plt.tight_layout()
plt.savefig("fig_07_02_03.png", dpi=150, bbox_inches="tight")
plt.show()
