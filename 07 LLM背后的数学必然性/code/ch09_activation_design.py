# -*- coding: utf-8 -*-
"""激活函数的设计：只要非线性就够了吗？

    relu(x)=max(x,0),  sigmoid(x)=1/(1+e^-x),  tanh(x),
    gelu(x)=0.5x(1+tanh(0.7978845608(x+0.044715x^3))),  swish(x)=x*sigmoid(x)
本脚本核对：两个线性层等价于一个线性层（非线性的必要性）、
固定初始化下各激活的逐层信号方差、输入梯度模长、ReLU 死亡比例、
以及 Swish/GELU 的导数出现负值（非单调）。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(2024)

SQRT2PI = 0.7978845608028654


def act(name, x):
    if name == "relu":
        return np.maximum(x, 0.0)
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))
    if name == "tanh":
        return np.tanh(x)
    if name == "gelu":
        u = SQRT2PI * (x + 0.044715 * x ** 3)
        return 0.5 * x * (1.0 + np.tanh(u))
    if name == "swish":
        return x / (1.0 + np.exp(-np.clip(x, -60, 60)))
    raise ValueError(name)


def dact(name, x):
    if name == "relu":
        return (x > 0).astype(float)
    if name == "sigmoid":
        s = 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))
        return s * (1 - s)
    if name == "tanh":
        t = np.tanh(x)
        return 1 - t ** 2
    if name == "gelu":
        u = SQRT2PI * (x + 0.044715 * x ** 3)
        t = np.tanh(u)
        du = SQRT2PI * (1 + 3 * 0.044715 * x ** 2)
        return 0.5 * (1 + t) + 0.5 * x * (1 - t ** 2) * du
    if name == "swish":
        s = 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))
        return s + x * s * (1 - s)
    raise ValueError(name)


# --- 1. 非线性必要性：两层线性 = 一层线性 ---
W1 = rng.normal(size=(64, 32)) / np.sqrt(32)
W2 = rng.normal(size=(16, 64)) / np.sqrt(64)
x0 = rng.normal(size=(128, 32))
two_layer = (x0 @ W1.T) @ W2.T
one_layer = x0 @ (W2 @ W1).T
linear_gap = np.max(np.abs(two_layer - one_layer))

# --- 2. 深层信号与梯度：宽 256，深 30 ---
width, depth, batch = 256, 30, 256
names = ["relu", "sigmoid", "tanh", "gelu", "swish"]
colors = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]
std_curves, grad_curves = {}, {}
stats = {}
x_init = rng.normal(size=(batch, width))

for name in names:
    Ws = [rng.normal(size=(width, width)) * np.sqrt(2.0 / width) for _ in range(depth)]
    h = x_init
    stds = []
    for W in Ws:
        z = h @ W
        h = act(name, z)
        stds.append(h.std())
    std_curves[name] = np.array(stds)
    # 反向：固定随机投影作为损失，梯度传回输入
    R = rng.normal(size=(batch, width))
    g = R
    grad_norms = []
    h = x_init
    cache = []
    for W in Ws:
        z = h @ W
        cache.append((h, z, W))
        h = act(name, z)
    loss = np.sum(h * R)
    for h_prev, z, W in reversed(cache):
        d = g * dact(name, z)
        g = d @ W.T
        grad_norms.append(np.linalg.norm(g))
    grad_curves[name] = np.array(grad_norms)      # 从输出往输入
    z_last = cache[-1][1]
    stats[name] = dict(
        std_last=float(h.std()),
        dead=float((z_last < 0).mean()),
        sat=float((np.abs(dact(name, z_last)) < 0.01).mean()),
        grad_in=float(np.linalg.norm(g)),
    )

# --- 3. 性质表：非单调、零中心、饱和 ---
xs = np.linspace(-6, 6, 4001)
props = {}
for name in names:
    d = dact(name, xs)
    props[name] = dict(
        min_deriv=float(d.min()),
        monotone=bool((d >= -1e-9).all()),
        mean_act=float(act(name, rng.normal(size=200000)).mean()),
        max_deriv=float(d.max()),
    )

fig, axes = plt.subplots(1, 3, figsize=(13.8, 3.9))
for name, c in zip(names, colors):
    axes[0].plot(xs, act(name, xs), color=c, label=name, lw=1.6)
axes[0].plot(xs, xs, "k:", lw=1, label="identity")
axes[0].set_xlim(-5, 5); axes[0].set_ylim(-1.5, 5)
axes[0].set_title("activation shapes"); axes[0].legend(fontsize=7)

for name, c in zip(names, colors):
    axes[1].semilogy(np.arange(1, depth + 1), np.maximum(std_curves[name], 1e-300), color=c, label=name)
axes[1].set_xlabel("layer"); axes[1].set_ylabel("std of activations")
axes[1].set_title("signal propagation (depth 30)"); axes[1].legend(fontsize=7)

for name, c in zip(names, colors):
    axes[2].semilogy(np.arange(1, depth + 1), np.maximum(grad_curves[name][::-1], 1e-300), color=c, label=name)
axes[2].set_xlabel("layer"); axes[2].set_ylabel("gradient norm at layer")
axes[2].set_title("backward signal (input at layer 1)"); axes[2].legend(fontsize=7)

plt.tight_layout()
plt.savefig("fig_07_09_activation_design.png", dpi=150, bbox_inches="tight")
plt.close()

print("two linear layers vs one: max abs diff = %.3e" % linear_gap)
print("std at layer 1 / layer 30: " + ", ".join(
    "%s %.3e/%.3e" % (nm, std_curves[nm][0], std_curves[nm][-1]) for nm in names))
print("input gradient norm (loss at layer 30): " + ", ".join(
    "%s %.3e" % (nm, stats[nm]["grad_in"]) for nm in names))
print("output-side gradient norm = %.3e" % np.linalg.norm(R))
print("log10(input grad / output grad): " + ", ".join(
    "%s %.2f" % (nm, np.log10(stats[nm]["grad_in"] / np.linalg.norm(R))) for nm in names))
print("max derivative: " + ", ".join("%s %.4f" % (nm, props[nm]["max_deriv"]) for nm in names))
print("ReLU dead-unit fraction (last layer) = %.4f" % stats["relu"]["dead"])
print("saturated fraction (|f'|<0.01, last layer): sigmoid %.4f, tanh %.4f"
      % (stats["sigmoid"]["sat"], stats["tanh"]["sat"]))
print("min derivative on [-6,6]: " + ", ".join(
    "%s %.4f" % (nm, props[nm]["min_deriv"]) for nm in names))
print("mean activation under N(0,1): " + ", ".join(
    "%s %.4f" % (nm, props[nm]["mean_act"]) for nm in names))
