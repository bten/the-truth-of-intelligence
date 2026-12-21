# -*- coding: utf-8 -*-
"""
UniVAE：基于Transformer的单模型、多尺度的VAE模型
参考：https://spaces.ac.cn/archives/8475
  - 用 UniAE 式 Attention Mask：解码只能看 [CLS] 与已生成的解码前缀；
  - 编码被压成定长向量（信息瓶颈），单层时解码侧秩 <= d；
  - 每层 [CLS] 都进入解码，形成多尺度；前 k 层用独立式 Mask 以保证解耦。
运行：python ch10_univae_mask.py
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(8475)
n_tok, n_dec = 4, 4
N = 1 + n_tok + n_dec          # [CLS] + 4 个输入 + 4 个解码位置
ENC = np.arange(0, n_tok + 1)
DEC = np.arange(n_tok + 1, N)


def build_mask(kind, k=0):
    """kind: 'unilm'（解码看整个输入） / 'univae'（解码只看 CLS） / 'indep'（前 k 层独立）。"""
    M = np.zeros((N, N), dtype=bool)
    M[np.ix_(ENC, ENC)] = True                     # 编码部分双向
    for i in DEC:
        M[i, i] = True                             # 自身
        M[i, DEC[DEC < i]] = True                  # 因果前缀
    if kind == 'unilm':
        M[np.ix_(DEC, ENC)] = True                 # 看整个输入序列
    elif kind == 'univae':
        M[DEC, 0] = True                           # 只看 [CLS]
    elif kind == 'indep':
        pass                                       # 与编码完全隔离
    return M


def forward(X0, masks, W):
    Wq, Wk, Wv = W
    X = X0.copy()
    for M in masks:
        Q, K, V = X @ Wq, X @ Wk, X @ Wv
        S = Q @ K.T / np.sqrt(X.shape[1])
        S = np.where(M, S, -1e9)
        S = S - S.max(axis=1, keepdims=True)
        A = np.exp(S)
        A /= A.sum(axis=1, keepdims=True)
        X = X + A @ V
    return X


d = 8
scale = 1.0 / np.sqrt(d)
W = (rng.normal(scale=scale, size=(d, d)),
     rng.normal(scale=scale, size=(d, d)),
     rng.normal(scale=scale, size=(d, d)))
X0 = rng.normal(size=(N, d))

M_unilm = build_mask('unilm')
M_univae = build_mask('univae')
M_hybrid0 = build_mask('indep')

# 1) 解码侧可见的输入链接数
print('UniLM 解码→输入 token 链接数：%d；UniVAE：%d'
      % (np.sum(M_unilm[np.ix_(DEC, ENC[1:])]), np.sum(M_univae[np.ix_(DEC, ENC[1:])])))
print('UniVAE 解码→[CLS] 链接数：%d' % np.sum(M_univae[np.ix_(DEC, [0])]))

# 2) 多层可达性：输出能否间接看到所有输入 token
def reach(masks):
    R = masks[0].astype(float)
    for M in masks[1:]:
        R = (M.astype(float) @ R) > 0
    return R > 0


print('4 层 UniVAE：解码行可达全部输入 token = %s'
      % bool(np.all(reach([M_univae] * 4)[np.ix_(DEC, ENC[1:])])))
print('4 层全独立 Mask：解码行可达输入 token = %s'
      % bool(np.all(reach([M_hybrid0] * 4)[np.ix_(DEC, ENC[1:])])))

# 3) 单层时的信息瓶颈：输出对输入的 Jacobian 秩
def jac_rank(mask, L):
    masks = [mask] * L
    y0 = forward(X0, masks, W)[DEC].ravel()
    J = np.zeros((y0.size, n_tok * d))
    for j in range(n_tok * d):
        Xp = X0.copy()
        Xp[1 + j // d, j % d] += 1e-5
        J[:, j] = (forward(Xp, masks, W)[DEC].ravel() - y0) / 1e-5
    s = np.linalg.svd(J, compute_uv=False)
    return int(np.sum(s > 1e-6 * s[0]))


print('单层 Jacobian 秩：UniVAE %d（第 1 层 CLS 还是常向量），UniVAE 两层 %d（<= d=%d），UniLM %d（可到 %d）'
      % (jac_rank(M_univae, 1), jac_rank(M_univae, 2), d, jac_rank(M_unilm, 2), n_tok * d))
print('参数共享：每层 3d^2=%d，独立编码/解码需 6d^2=%d；4 层共 %d 维编码（降维前）'
      % (3 * d * d, 6 * d * d, 4 * d))

# ---- 画图 ----
labels = ['[CLS]'] + ['x%d' % i for i in range(1, n_tok + 1)] + ['y%d' % i for i in range(1, n_dec + 1)]
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
for ax, M, title in [(axes[0], M_unilm, '(a) UniLM 式：解码看整个输入'),
                     (axes[1], M_univae, '(b) UniAE 式：解码只看 [CLS]'),
                     (axes[2], M_hybrid0, '(c) 前 k 层独立式（k=2 的第 0 层）')]:
    ax.imshow(M, cmap='Blues', vmin=0, vmax=1.4)
    ax.set_xticks(range(N)); ax.set_xticklabels(labels, rotation=90, fontsize=8)
    ax.set_yticks(range(N)); ax.set_yticklabels(labels, fontsize=8)
    ax.axhline(n_tok + 0.5, color='k', lw=0.8)
    ax.axvline(n_tok + 0.5, color='k', lw=0.8)
    ax.set_title(title, fontsize=10)
plt.tight_layout()
plt.savefig('fig_05_10_univae_mask.png', dpi=150, bbox_inches='tight')
plt.close()
print('图片已保存: fig_05_10_univae_mask.png')
