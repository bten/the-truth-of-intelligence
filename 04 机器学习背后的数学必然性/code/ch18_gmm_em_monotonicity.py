"""验证 GMM 中 EM 算法的对数似然单调不减定理。

依据 eriklindernoren/ML-From-Scratch 的 gaussian_mixture_model.py：
E 步 responsibility r_ik = P(z=k|x_i)，M 步用加权样本重估均值/协方差/先验。
理论保证：每轮 EM 后对数似然 L(θ)=Σ_i log Σ_k π_k N(x_i|μ_k,Σ_k) 单调不减，
因为 Jensen 下界在 E 步取到紧（q=r 时 KL=0），M 步抬高该下界。
"""
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(7)
# 构造三团各向异性高斯混合数据
centers = np.array([[-3.0, -2.0], [0.5, 3.0], [4.0, -1.5]])
covs = [np.array([[0.7, 0.4], [0.4, 0.5]]),
        np.array([[0.5, -0.3], [-0.3, 0.8]]),
        np.array([[0.6, 0.1], [0.1, 0.4]])]
X = np.vstack([np.random.multivariate_normal(c, S, 150) for c, S in zip(centers, covs)])
N, D = X.shape
K = 3


def gaussian_pdf(X, mean, cov):
    cov = cov + 1e-6 * np.eye(D)
    inv = np.linalg.inv(cov)
    det = np.linalg.det(cov)
    diff = X - mean
    expo = np.exp(-0.5 * np.einsum('ij,jk,ik->i', diff, inv, diff))
    return expo / np.sqrt((2 * np.pi) ** D * det)


# 初始化
means = X[np.random.choice(N, K, replace=False)].copy()
covariances = [np.cov(X.T) for _ in range(K)]
priors = np.ones(K) / K

log_likelihoods = []
for it in range(60):
    # ---- E 步 ----
    likes = np.column_stack([priors[k] * gaussian_pdf(X, means[k], covariances[k]) for k in range(K)])
    likes = np.maximum(likes, 1e-300)
    total = likes.sum(axis=1, keepdims=True)
    resp = likes / total
    log_likelihoods.append(np.log(total).sum())

    # ---- M 步 ----
    for k in range(K):
        r = resp[:, k]
        nk = r.sum()
        means[k] = (r[:, None] * X).sum(axis=0) / nk
        diff = X - means[k]
        covariances[k] = (diff.T * r) @ diff / nk
        priors[k] = nk / N

log_likelihoods = np.array(log_likelihoods)
diffs = np.diff(log_likelihoods)
labels = resp.argmax(axis=1)
print(f"对数似然: 初值 {log_likelihoods[0]:.2f} → 终值 {log_likelihoods[-1]:.2f}")
print(f"相邻增量最小值: {diffs.min():.6e} (应 >= 0)")
print(f"单调不减是否成立: {np.all(diffs > -1e-8)}")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
colors = ['#e74c3c', '#3498db', '#2ecc71']
for k in range(K):
    pts = X[labels == k]
    axes[0].scatter(pts[:, 0], pts[:, 1], c=colors[k], s=18, alpha=0.7, label=f'簇 {k}')
    axes[0].scatter(*means[k], c='black', marker='x', s=160, linewidths=3)
axes[0].set_title('EM 收敛后的 GMM 聚类（× 为学到的均值）')
axes[0].legend(); axes[0].grid(alpha=0.3)

axes[1].plot(log_likelihoods, 'b-', lw=2.2, label='对数似然 L(θ)')
axes[1].set_xlabel('EM 迭代轮数'); axes[1].set_ylabel('log-likelihood')
axes[1].set_title('对数似然单调不减（Jensen 下界逐轮抬高）')
axes[1].axhline(log_likelihoods[-1], color='r', ls='--', alpha=0.6, label='收敛值')
axes[1].legend(); axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('fig_04_18_gmm_em_monotonicity.png', dpi=150)
plt.show()
