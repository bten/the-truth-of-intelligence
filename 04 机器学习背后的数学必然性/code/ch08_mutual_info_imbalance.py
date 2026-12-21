"""互信息视角下的类别不平衡：logits 应该拟合的是 log p(y|x)/p(y)。

设 K 类先验为 pi_y。若把模型写成

    log p(y|x) ~ f_y(x) + tau * log pi_y,

则 f_y 拟合的是逐点互信息 PMI = log[p(y|x)/p(y)]。训练损失仍是交叉熵，
只是 softmax 的输入换成 f + tau log pi。本脚本核对：

1) 训练侧：加权交叉熵（权 1/pi）与 logit adjustment（在 logit 内加先验）
   学到同一个决策方向，而普通交叉熵偏向多数类；
2) 推理侧：argmax(f + log pi) 最大化总体准确率，argmax(f) 最大化各类均衡的
   准确率——选择哪一个由评测指标决定，而不是由 loss 决定；
3) 互信息 I(Y;Yhat) 随决策规则变化，给出"均衡"的定量度量。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(7615)

K = 3
prior = np.array([0.80, 0.15, 0.05])
means = np.array([[-1.2, -0.8], [1.3, -0.5], [0.0, 1.6]])
N_TRAIN, N_TEST = 2400, 3000


def make_data(n):
    y = rng.choice(K, size=n, p=prior)
    x = means[y] + rng.normal(size=(n, 2))
    return x, y


Xtr, ytr = make_data(N_TRAIN)
Xte, yte = make_data(N_TEST)
log_pi = np.log(prior)


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def train(loss_kind, tau=1.0, steps=2500, lr=0.5, l2=1e-3):
    W = np.zeros((2, K))
    b = np.zeros(K)
    n = len(ytr)
    Y = np.eye(K)[ytr]
    if loss_kind == "weighted":
        w = (1.0 / prior)
        w = w / w.mean()
        sw = w[ytr][:, None]
    for _ in range(steps):
        f = Xtr @ W + b
        if loss_kind == "la":
            z = f + tau * log_pi
            P = softmax(z)
            G = (P - Y) / n
        elif loss_kind == "weighted":
            z = f
            P = softmax(z)
            G = sw * (P - Y) / n
        else:
            z = f
            P = softmax(z)
            G = (P - Y) / n
        gW = Xtr.T @ G + l2 * W
        gb = G.sum(axis=0)
        W -= lr * gW
        b -= lr * gb
    return W, b


def logits(W, b, X):
    return X @ W + b


def metrics(z_pred, y_true):
    yhat = z_pred.argmax(axis=1)
    overall = float(np.mean(yhat == y_true))
    recalls = [float(np.mean(yhat[y_true == k] == k)) for k in range(K)]
    balanced = float(np.mean(recalls))
    # 混淆矩阵与互信息 I(Y;Yhat)
    C = np.zeros((K, K))
    for t, p in zip(y_true, yhat):
        C[t, p] += 1
    P = C / C.sum()
    py = P.sum(axis=1, keepdims=True)
    ph = P.sum(axis=0, keepdims=True)
    mask = P > 0
    mi = float(np.sum(P[mask] * np.log(P[mask] / (py @ ph)[mask])))
    return overall, balanced, recalls, yhat, mi, C


models = {
    "plain": train("plain"),
    "weighted": train("weighted"),
    "la_tau0.5": train("la", tau=0.5),
    "la_tau1": train("la", tau=1.0),
    "la_tau2": train("la", tau=2.0),
}

results = {}
for name, (W, b) in models.items():
    f = logits(W, b, Xte)
    if name.startswith("la"):
        tau = float(name.split("tau")[1])
        results[name + " | argmax f (balanced)"] = metrics(f, yte)
        results[name + " | argmax f+tau log pi (overall)"] = metrics(f + tau * log_pi, yte)
    elif name == "weighted":
        results[name + " | argmax f"] = metrics(f, yte)
    else:
        results[name + " | argmax f"] = metrics(f, yte)
        results[name + " | argmax f-log pi (post-hoc)"] = metrics(f - log_pi, yte)

for name, (overall, balanced, recalls, yhat, mi, C) in results.items():
    print(f"{name:52s} overall={overall:.4f} balanced={balanced:.4f} "
          f"recalls={np.round(recalls,4).tolist()} MI={mi:.4f}")

# 决策一致性：普通 CE 事后平移 vs LA 训练
Wp, bp = models["plain"]
Wl, bl = models["la_tau1"]
f_plain = logits(Wp, bp, Xte)
f_la = logits(Wl, bl, Xte)
y_plain_shift = (f_plain - log_pi).argmax(axis=1)
y_la_bal = f_la.argmax(axis=1)
disagree = float(np.mean(y_plain_shift != y_la_bal))
print(f"decision disagreement (plain post-hoc vs LA balanced): {disagree:.4f}")
f_weighted = Xte @ models["weighted"][0] + models["weighted"][1]
y_weighted = f_weighted.argmax(axis=1)
print(f"weighted vs LA balanced disagreement: {np.mean(y_weighted != y_la_bal):.4f}")

# tau 扫描：LA 的均衡解 f_LA 与普通 CE 的事后平移 f_plain - tau*log(pi) 同解，
# 因此无需为每个 tau 重新训练，直接在普通 CE 的解上平移即可。
taus = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0])
bal_curve, ovr_curve = [], []
for tau in taus:
    bal_curve.append(metrics(f_plain - tau * log_pi, yte)[1])
    ovr_curve.append(metrics(f_plain, yte)[0])
print("tau sweep balanced:", np.round(bal_curve, 4).tolist())
print("tau sweep overall :", np.round(ovr_curve, 4).tolist())

# ---------- 作图 ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

ax = axes[0]
names = ["plain\nargmax f", "plain\npost-hoc shift", "weighted", "LA $\\tau$=1\nargmax f"]
ov = [results["plain | argmax f"][0], results["plain | argmax f-log pi (post-hoc)"][0],
      results["weighted | argmax f"][0], results["la_tau1 | argmax f (balanced)"][0]]
ba = [results["plain | argmax f"][1], results["plain | argmax f-log pi (post-hoc)"][1],
      results["weighted | argmax f"][1], results["la_tau1 | argmax f (balanced)"][1]]
xpos = np.arange(len(names))
ax.bar(xpos - 0.18, ov, 0.36, label="overall", color="#2b6cb0")
ax.bar(xpos + 0.18, ba, 0.36, label="balanced", color="#c05621")
ax.set_xticks(xpos)
ax.set_xticklabels(names, fontsize=8)
ax.set_ylim(0.5, 1.0)
ax.set_title("Training/inference rule decides which metric wins")
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)

ax = axes[1]
ax.plot(taus, bal_curve, "o-", label="balanced (argmax f)")
ax.plot(taus, ovr_curve, "s--", label="overall (argmax f+$\\tau\\log\\pi$)")
ax.set_xlabel(r"$\tau$")
ax.set_ylabel("accuracy")
ax.set_title(r"Prior exponent $\tau$ trades the two metrics")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[2]
C = results["plain | argmax f"][5]
im = ax.imshow(C, cmap="Blues")
ax.set_xticks(range(K))
ax.set_yticks(range(K))
ax.set_xlabel("predicted")
ax.set_ylabel("true")
ax.set_title("Plain CE: majority class dominates predictions")
for i in range(K):
    for j in range(K):
        ax.text(j, i, int(C[i, j]), ha="center", va="center",
                color="white" if C[i, j] > C.max() / 2 else "black", fontsize=9)
plt.colorbar(im, ax=ax, fraction=0.046)

plt.tight_layout()
plt.savefig("fig_04_08_mutual_info_imbalance.png", dpi=150, bbox_inches="tight")
print("saved fig_04_08_mutual_info_imbalance.png")
