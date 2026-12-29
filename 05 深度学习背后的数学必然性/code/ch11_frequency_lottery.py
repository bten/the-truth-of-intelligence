"""5.9.12 模加法网络的傅里叶频率机制（单频单元与频率彩票）教学验算。
来源 https://huggingface.co/blog/ambi-smiles/the-chord-that-calls-a-frequency
本脚本在 p=23、隐层 64、全数据的缩小设定上复现三类现象：单元变成单频正弦、
初始频谱预测最终频率、擦除初始 F 分量后单元不再落回 F。"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

P, H, STEPS, LR = 23, 64, 3000, 1e-3


def make_data(p):
    X = np.zeros((p, p, 2 * p))
    for a in range(p):
        for b in range(p):
            X[a, b, a] = 1.0
            X[a, b, p + b] = 1.0
    Y = (np.arange(p)[:, None] + np.arange(p)[None, :]) % p
    return X.reshape(-1, 2 * p), Y.reshape(-1)


def train(W1, b1, W2, b2, Xt, Yt, steps=STEPS, lr=LR):
    W1, b1, W2, b2 = (z.copy() for z in (W1, b1, W2, b2))
    params = [W1, b1, W2, b2]
    m = [np.zeros_like(z) for z in params]
    v = [np.zeros_like(z) for z in params]
    n = len(Yt)
    idx = np.arange(n)
    for t in range(1, steps + 1):
        Hh = np.maximum(Xt @ W1 + b1, 0.0)
        L = Hh @ W2 + b2
        L -= L.max(1, keepdims=True)
        Pp = np.exp(L)
        Pp /= Pp.sum(1, keepdims=True)
        G = Pp.copy()
        G[idx, Yt] -= 1.0
        G /= n
        gW2 = Hh.T @ G
        gb2 = G.sum(0)
        GH = (G @ W2.T) * (Hh > 0)
        gW1 = Xt.T @ GH
        gb1 = GH.sum(0)
        for i, (par, g) in enumerate(zip(params, [gW1, gb1, gW2, gb2])):
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            par -= lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
    return params


def spec(w, p):
    """单元权重在两组输入上的总功率谱（k=1..p-1 的实值频率，k 与 p-k 合并）。"""
    fa = np.fft.rfft(w[:p])
    fb = np.fft.rfft(w[p:])
    return np.abs(fa[1:]) ** 2 + np.abs(fb[1:]) ** 2


def band(w, p, k):
    """长度 p 向量在频率 k 上的傅里叶分量（实向量）。"""
    x = np.arange(p)
    c = np.mean(w * np.exp(-2j * np.pi * k * x / p))
    return 2.0 * np.real(c * np.exp(2j * np.pi * k * x / p))


p = P
rng = np.random.default_rng(0)
Xt, Yt = make_data(p)
W1 = rng.normal(0, 1 / np.sqrt(2 * p), (2 * p, H))
b1 = np.zeros(H)
W2 = rng.normal(0, 1 / np.sqrt(H), (H, p))
b2 = np.zeros(p)
S_init = np.array([spec(W1[:, j], p) for j in range(H)])          # 训练前频谱
W1f, b1f, W2f, b2f = train(W1, b1, W2, b2, Xt, Yt)
logits = np.maximum(Xt @ W1f + b1f, 0) @ W2f + b2f
acc = float((logits.argmax(1) == Yt).mean())
S_fin = np.array([spec(W1f[:, j], p) for j in range(H)])
conc = S_fin.max(1) / S_fin.sum(1)
top_fin = S_fin.argmax(1) + 1
top_init = S_init.argmax(1) + 1
focused = conc > 0.8
print('train acc', round(acc, 4), '| focused units', int(focused.sum()), '/', H)
assert acc > 0.99 and focused.sum() >= 20

# ---------- 频率直方图与初始频谱的预测力 ----------
freqs, cnts = np.unique(top_fin[focused], return_counts=True)
match = float((top_init[focused] == top_fin[focused]).mean())
chance = 1.0 / (p // 2)
print('frequency histogram (focused):', dict(zip(freqs.tolist(), cnts.tolist())))
print('initial argmax == final frequency:', round(match, 3), '| chance', round(chance, 3))
assert match > 3 * chance

# ---------- 擦除干预：删去单元初始权重中频率 F 的分量 ----------
F = int(freqs[np.argmax(cnts)])
units = np.where(focused & (top_fin == F))[0][:5]
G = (F % (p // 2)) + 1 if ((F % (p // 2)) + 1) != F else F + 1
res_erase, res_ctrl = [], []
for j in units:
    for tag, k in (('erase', F), ('ctrl', G)):
        A = W1.copy()
        A[:p, j] -= band(W1[:p, j], p, k)
        A[p:, j] -= band(W1[p:, j], p, k)
        B = W2.copy()
        B[j, :] -= band(W2[j, :], p, k)
        O1, O2, O3, O4 = train(A, b1, B, b2, Xt, Yt)
        s = spec(O1[:, j], p)
        land = int(s.argmax() + 1)
        if tag == 'erase':
            res_erase.append(land == F)
        else:
            res_ctrl.append(land == F)
print('F =', F, '| units tested:', units.tolist())
print('erase-F returns to F:', sum(res_erase), '/', len(res_erase))
print('erase-other keeps F:', sum(res_ctrl), '/', len(res_ctrl))
assert sum(res_erase) <= 1 and sum(res_ctrl) >= len(res_ctrl) - 1

fig, axes = plt.subplots(1, 3, figsize=(12.5, 4), layout='constrained')
ax = axes[0]
ax.bar(freqs, cnts, color='#166075')
ax.axvline(F, ls=':', color='#c0392b')
ax.annotate(f'F={F}', (F, cnts.max()), textcoords='offset points', xytext=(4, -12), color='#c0392b')
ax.set(xlabel='final frequency k', ylabel='units', title='Focused units end on one frequency')

ax = axes[1]
ax.bar([0, 1], [match, chance], color=['#166075', '#95a5a6'], width=0.55)
ax.set_xticks([0, 1]); ax.set_xticklabels(['initial argmax\n= final', 'chance'])
ax.set(ylim=(0, 1.0), ylabel='fraction of focused units', title='Initial spectrum predicts the frequency')
for x, v in zip([0, 1], [match, chance]):
    ax.text(x, v + 0.02, f'{v:.2f}', ha='center', fontsize=9)

ax = axes[2]
vals = [np.mean(res_erase), np.mean(res_ctrl), chance]
ax.bar([0, 1, 2], vals, color=['#c0392b', '#166075', '#95a5a6'], width=0.6)
ax.set_xticks([0, 1, 2]); ax.set_xticklabels(['erase F', 'erase other', 'chance'])
ax.set(ylim=(0, 1.05), ylabel='fraction returning to F', title=f'Erase initial Fourier band F={F}')
for x, v in enumerate(vals):
    ax.text(x, v + 0.02, f'{v:.2f}', ha='center', fontsize=9)

for a in axes:
    a.spines[['right', 'top']].set_visible(False)
fig.savefig(Path(__file__).with_name('fig_05_11_frequency_lottery.png'), dpi=150)
print('saved fig_05_11_frequency_lottery.png')
