# -*- coding: utf-8 -*-
"""CRF 层的损失：负对数似然 = log Z - s(y)，梯度 = 边缘概率 - onehot。

    NLL = log Z(x) - [ sum_t h_t(y_t) + sum_t g(y_t,y_{t+1}) ]
    d NLL / d h_t(a) = p(y_t=a|x) - 1[y_t=a]
    d NLL / d g(a,b) = p(y_t=a,y_{t+1}=b|x) - 1[y_t=a,y_{t+1}=b]
本脚本用前向算法算 log Z（与 k^n 暴力枚举核对），用中心差分核对梯度，
并在带有强转移约束的合成数据上对比逐帧 softmax 与 CRF 的测试损失、
路径准确率与非法转移率。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from itertools import product

np.random.seed(11)

k, n, d = 4, 6, 8
# 合法转移：s->{s,b}, b->{m,e}, m->{m,e}, e->{s,b}
ALLOWED = {(0, 0), (0, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 0), (3, 1)}
G_true = np.full((k, k), -8.0)
for a, b in ALLOWED:
    G_true[a, b] = 1.2
W_true = 2.0 * np.random.randn(d, k)
X_all = 0.7 * np.random.randn(900, n, d)


def sample_sequences(h, G, rng):
    N = h.shape[0]
    y = np.zeros((N, n), dtype=int)
    logits = h[:, 0]
    prob = np.exp(logits - logits.max(axis=1, keepdims=True))
    prob /= prob.sum(axis=1, keepdims=True)
    y[:, 0] = (prob.cumsum(axis=1) < rng.random((N, 1))).sum(axis=1).clip(0, k - 1)
    for t in range(1, n):
        logits = h[:, t] + G[y[:, t - 1]]
        prob = np.exp(logits - logits.max(axis=1, keepdims=True))
        prob /= prob.sum(axis=1, keepdims=True)
        y[:, t] = (prob.cumsum(axis=1) < rng.random((N, 1))).sum(axis=1).clip(0, k - 1)
    return y


rng = np.random.default_rng(3)
Y_all = sample_sequences(X_all @ W_true, G_true, rng)
X_tr, Y_tr = X_all[:400], Y_all[:400]
X_te, Y_te = X_all[400:], Y_all[400:]


def logsumexp(a, axis=None):
    m = np.max(a, axis=axis, keepdims=True)
    out = m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))
    return np.squeeze(out, axis=axis) if axis is not None else float(out.item())


def forward_backward(h, G):
    """返回 log Z、一元边缘、相邻边缘。h: (n,k)，G: (k,k)。"""
    alpha = np.zeros((n, k))
    alpha[0] = h[0]
    for t in range(1, n):
        alpha[t] = logsumexp(alpha[t - 1][:, None] + G, axis=0) + h[t]
    logZ = logsumexp(alpha[-1])
    beta = np.zeros((n, k))
    for t in range(n - 2, -1, -1):
        beta[t] = logsumexp(G + (h[t + 1] + beta[t + 1])[None, :], axis=1)
    marg = np.exp(alpha + beta - logZ)
    pair = np.zeros((n - 1, k, k))
    for t in range(n - 1):
        pair[t] = np.exp(alpha[t][:, None] + G + (h[t + 1] + beta[t + 1])[None, :] - logZ)
    return logZ, marg, pair


def viterbi(h, G):
    delta = h[0].copy()
    back = np.zeros((n, k), dtype=int)
    for t in range(1, n):
        cand = delta[:, None] + G
        back[t] = cand.argmax(axis=0)
        delta = cand.max(axis=0) + h[t]
    path = np.zeros(n, dtype=int)
    path[-1] = int(delta.argmax())
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def scores_of(h, G, y):
    s = h[np.arange(n), y].sum()
    s += sum(G[y[t], y[t + 1]] for t in range(n - 1))
    return s


# --- 1. log Z 前向算法 vs 暴力枚举（单条样本） ---
hs = X_all[0] @ W_true
logZ_fw, marg0, pair0 = forward_backward(hs, G_true)
paths = np.array(list(product(range(k), repeat=n)))
sc = hs[np.arange(n), paths].sum(axis=1)
for t in range(n - 1):
    sc = sc + G_true[paths[:, t], paths[:, t + 1]]
logZ_brute = logsumexp(sc)
marg_brute = np.array([[np.exp(sc - logZ_brute)[paths[:, t] == a].sum() for a in range(k)] for t in range(n)])
err_logZ = abs(logZ_fw - logZ_brute)
err_marg = np.max(np.abs(marg0 - marg_brute))

# --- 2. 梯度：边缘概率 - onehot，与中心差分对照 ---
yy = Y_all[0]
onehot = np.zeros((n, k)); onehot[np.arange(n), yy] = 1.0
pair_oh = np.zeros((n - 1, k, k))
for t in range(n - 1):
    pair_oh[t, yy[t], yy[t + 1]] = 1.0
grad_h = marg0 - onehot
grad_G = pair0.sum(axis=0) - pair_oh.sum(axis=0)


def nll_of(hv, gv):
    return forward_backward(hv.reshape(n, k), gv.reshape(k, k))[0] - scores_of(hv.reshape(n, k), gv.reshape(k, k), yy)


eps = 1e-6
num_h = np.zeros((n, k)); num_G = np.zeros((k, k))
for t in range(n):
    for a in range(k):
        hp = hs.copy(); hp[t, a] += eps
        hm = hs.copy(); hm[t, a] -= eps
        num_h[t, a] = (nll_of(hp, G_true) - nll_of(hm, G_true)) / (2 * eps)
for a in range(k):
    for b in range(k):
        gp = G_true.copy(); gp[a, b] += eps
        gm = G_true.copy(); gm[a, b] -= eps
        num_G[a, b] = (nll_of(hs, gp) - nll_of(hs, gm)) / (2 * eps)
err_grad = max(np.max(np.abs(num_h - grad_h)), np.max(np.abs(num_G - grad_G)))


# --- 3. 训练：逐帧 softmax vs CRF ---
def train_crf(X, Y, iters=500, lr=2.0):
    W = np.zeros((d, k)); G = np.zeros((k, k))
    hist = []
    for it in range(iters):
        gW = np.zeros_like(W); gG = np.zeros_like(G); tot = 0.0
        for i in range(len(X)):
            h = X[i] @ W
            logZ, marg, pair = forward_backward(h, G)
            oh = np.zeros((n, k)); oh[np.arange(n), Y[i]] = 1.0
            po = np.zeros((n - 1, k, k))
            for t in range(n - 1):
                po[t, Y[i, t], Y[i, t + 1]] = 1.0
            tot += logZ - scores_of(h, G, Y[i])
            dh = marg - oh
            gW += X[i].T @ dh
            gG += pair.sum(axis=0) - po.sum(axis=0)
        W -= lr * gW / len(X); G -= lr * gG / len(X)
        hist.append(tot / len(X))
    return W, G, np.array(hist)


def train_frame(X, Y, iters=300, lr=1.0):
    W = np.zeros((d, k))
    hist = []
    for it in range(iters):
        gW = np.zeros_like(W); tot = 0.0
        for i in range(len(X)):
            h = X[i] @ W
            h = h - h.max(axis=1, keepdims=True)
            lp = h - np.log(np.exp(h).sum(axis=1, keepdims=True))
            tot -= lp[np.arange(n), Y[i]].sum()
            oh = np.zeros((n, k)); oh[np.arange(n), Y[i]] = 1.0
            gW += X[i].T @ (np.exp(lp) - oh)
        W -= lr * gW / len(X)
        hist.append(tot / len(X))
    return W, np.array(hist)


def eval_frame(X, Y, W):
    nll = 0.0; tok = 0; exact = 0; illegal = 0; trans = 0
    for i in range(len(X)):
        h = X[i] @ W
        h = h - h.max(axis=1, keepdims=True)
        lp = h - np.log(np.exp(h).sum(axis=1, keepdims=True))
        nll -= lp[np.arange(n), Y[i]].sum()
        pred = lp.argmax(axis=1)
        tok += (pred == Y[i]).sum(); exact += int((pred == Y[i]).all())
        for t in range(n - 1):
            trans += 1
            illegal += int((pred[t], pred[t + 1]) not in ALLOWED)
    N = len(X)
    return nll / N, tok / (N * n), exact / N, illegal / trans


def eval_crf(X, Y, W, G):
    nll = 0.0; tok = 0; exact = 0; illegal = 0; trans = 0
    for i in range(len(X)):
        h = X[i] @ W
        logZ, _, _ = forward_backward(h, G)
        nll += logZ - scores_of(h, G, Y[i])
        pred = viterbi(h, G)
        tok += (pred == Y[i]).sum(); exact += int((pred == Y[i]).all())
        for t in range(n - 1):
            trans += 1
            illegal += int((pred[t], pred[t + 1]) not in ALLOWED)
    N = len(X)
    return nll / N, tok / (N * n), exact / N, illegal / trans


W_f, hist_f = train_frame(X_tr, Y_tr)
W_c, G_c, hist_c = train_crf(X_tr, Y_tr)
nll_f_tr, tok_f_tr, ex_f_tr, il_f_tr = eval_frame(X_tr, Y_tr, W_f)
nll_c_tr, tok_c_tr, ex_c_tr, il_c_tr = eval_crf(X_tr, Y_tr, W_c, G_c)
nll_f_te, tok_f_te, ex_f_te, il_f_te = eval_frame(X_te, Y_te, W_f)
nll_c_te, tok_c_te, ex_c_te, il_c_te = eval_crf(X_te, Y_te, W_c, G_c)

fig, axes = plt.subplots(1, 3, figsize=(13.8, 3.9))
axes[0].plot(hist_f, label="per-frame softmax")
axes[0].plot(hist_c, label="linear-chain CRF")
axes[0].set_xlabel("iteration"); axes[0].set_ylabel("train NLL per sequence")
axes[0].set_title("training loss"); axes[0].legend(fontsize=8)

w = 0.2
xs = np.arange(2)
axes[1].bar(xs - 1.5 * w, [tok_f_tr, tok_f_te], width=w, label="frame-token")
axes[1].bar(xs - 0.5 * w, [tok_c_tr, tok_c_te], width=w, label="CRF-token")
axes[1].bar(xs + 0.5 * w, [ex_f_tr, ex_f_te], width=w, label="frame-exact")
axes[1].bar(xs + 1.5 * w, [ex_c_tr, ex_c_te], width=w, label="CRF-exact")
axes[1].set_xticks(xs); axes[1].set_xticklabels(["train", "test"])
axes[1].set_ylabel("accuracy"); axes[1].set_title("token / sequence accuracy")
axes[1].legend(fontsize=7)

axes[2].bar([0, 1], [il_f_te, il_c_te], color=["tab:orange", "tab:blue"])
axes[2].set_xticks([0, 1]); axes[2].set_xticklabels(["per-frame", "CRF"])
axes[2].set_ylabel("illegal transition rate")
axes[2].set_title("structural violations on test")

plt.tight_layout()
plt.savefig("fig_04_21_crf_intro.png", dpi=150, bbox_inches="tight")
plt.close()

print("n = %d, k = %d, d = %d, paths per sample = %d" % (n, k, d, k ** n))
print("forward log Z = %.12f, brute log Z = %.12f, diff = %.3e" % (logZ_fw, logZ_brute, err_logZ))
print("marginal max abs err vs brute = %.3e" % err_marg)
print("gradient max abs err vs finite difference = %.3e" % err_grad)
print("test NLL/sequence: per-frame = %.6f, CRF = %.6f" % (nll_f_te, nll_c_te))
print("test token acc: per-frame = %.4f, CRF = %.4f" % (tok_f_te, tok_c_te))
print("test exact-sequence acc: per-frame = %.4f, CRF = %.4f" % (ex_f_te, ex_c_te))
print("test illegal transition rate: per-frame = %.4f, CRF = %.4f" % (il_f_te, il_c_te))
print("avg marginals sum to one: max dev = %.3e" % np.max(np.abs(marg0.sum(axis=1) - 1)))
print("pair marginals sum to one: max dev = %.3e" % np.max(np.abs(pair0.sum(axis=(1, 2)) - 1)))
