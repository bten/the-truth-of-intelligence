# -*- coding: utf-8 -*-
"""
RoFormerV2 的结构简化：去 Bias、RMS Norm、Post Norm + α 斜坡

参考：苏剑林《RoFormerV2：自然语言理解的极限探索》
      https://spaces.ac.cn/archives/8998

三个可量化的点：
  1) 去掉所有 bias、把 LayerNorm 换成无 gamma 的 RMS Norm，参数量只省
     约 1.6/d，FLOPs 几乎不变——速度提升来自算子融合与少一次归约，
     而不是参数变少。
  2) 同一参数量下，"压榨"性能靠的是训练策略：把残差写成
        x_{t+1} = Norm(x_t + alpha F(x_t))，
     并令 alpha 从 0 线性升到 1，可在初始阶段抑制残差分支。
     本脚本量到的是：alpha=1 时首末层梯度范数比为 0.63，alpha=0.1 时
     为 1.01——alpha 斜坡把各层梯度尺度拉平。玩具模型太浅，
     固定 alpha=1 也能收敛；"必须用斜坡"是更深模型上的经验结论。
  3) RMS Norm 与 Layer Norm 只在激活均值非零时有差别：
        RMS(x) = x / sqrt(mean(x^2)),
        LN(x)  = (x - mu) / sqrt(var),
     二者相差因子 sqrt(1 - mu^2/ms)，均值接近 0 时差别为 O(mu^2)。

运行：python ch13_roformer_v2.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams["axes.unicode_minus"] = False
try:
    fm.fontManager.addfont("C:/Windows/Fonts/simhei.ttf")
    plt.rcParams["font.sans-serif"] = ["SimHei"]
except Exception:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

rng = np.random.default_rng(8)
out_dir = os.path.dirname(os.path.abspath(__file__))

d, L, batch = 24, 24, 128
X = rng.normal(size=(batch, d))
Y = np.tanh(X @ rng.normal(size=(d, d)) / np.sqrt(d)) * 0.5

def ln_fwd(x, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    inv = 1.0 / np.sqrt(var + eps)
    xhat = (x - mu) * inv
    return xhat, (xhat, inv)

def ln_bwd(dy, cache):
    xhat, inv = cache
    return inv * (dy - dy.mean(-1, keepdims=True)
                  - xhat * (dy * xhat).mean(-1, keepdims=True))

def init_params():
    return [(rng.normal(size=(d, d)) / np.sqrt(d), np.zeros(d)) for _ in range(L)]

def forward(params, mode, alpha):
    caches = []
    h = X
    for W, b in params:
        h_in = h
        z = h_in @ W + b
        t = np.tanh(z)
        if mode == "post":
            v = h_in + alpha * t
            h, c = ln_fwd(v)
            caches.append(("post", h_in, t, c, W))
        else:
            n, c = ln_fwd(z)
            t = np.tanh(n)
            h = h_in + alpha * t
            caches.append(("pre", h_in, n, t, c, W))
    hf, cf = ln_fwd(h)
    loss = 0.5 * np.mean((hf - Y) ** 2)
    return loss, (caches, cf, hf)

def backward(params, cache, alpha):
    caches, cf, hf = cache
    dh = (hf - Y) / hf.size
    dh = ln_bwd(dh, cf)
    grads = [None] * len(params)
    for l in reversed(range(len(params))):
        W, b = params[l]
        if caches[l][0] == "post":
            _, h_prev, t, c, _ = caches[l]
            dv = ln_bwd(dh, c)
            dh = dv.copy()
            dt = alpha * dv
            dz = dt * (1 - t ** 2)
            grads[l] = (h_prev.T @ dz, dz.sum(0))
            dh = dh + dz @ W.T
        else:
            _, h_prev, n, t, c, _ = caches[l]
            dh_next = dh
            dt = alpha * dh_next
            dn = dt * (1 - t ** 2)
            dz = ln_bwd(dn, c)
            grads[l] = (h_prev.T @ dz, dz.sum(0))
            dh = dh_next + dz @ W.T
    return grads

# ----------------------------------------------------------------------
# 0) 梯度校验
# ----------------------------------------------------------------------
params_small = init_params()[:4]
_, cache_small = forward(params_small, "post", 1.0)
g_small = backward(params_small, cache_small, 1.0)
errs = []
for l in (0, 2):
    for _ in range(3):
        i = rng.integers(0, d); j = rng.integers(0, d)
        old = params_small[l][0][i, j]
        eps = 1e-6
        params_small[l][0][i, j] = old + eps
        lp, _ = forward(params_small, "post", 1.0)
        params_small[l][0][i, j] = old - eps
        lm, _ = forward(params_small, "post", 1.0)
        params_small[l][0][i, j] = old
        num = (lp - lm) / (2 * eps)
        errs.append(abs(num - g_small[l][0][i, j]) / (abs(num) + 1e-12))
print("=== 手写反向的梯度校验（4 层 Post-LN）===")
print("最大相对误差 = %.2e" % max(errs))

# ----------------------------------------------------------------------
# 1) 初始化时的逐层梯度范数
# ----------------------------------------------------------------------
print("\n=== 初始化时各层 ||dW_l||（L=%d）===" % L)
profiles = {}
for name, mode, alpha in (("Post-LN α=1", "post", 1.0),
                          ("Post-LN α=0.1", "post", 0.1),
                          ("Pre-LN α=1", "pre", 1.0)):
    p = init_params()
    _, c = forward(p, mode, alpha)
    g = backward(p, c, alpha)
    profiles[name] = np.array([np.linalg.norm(gw) for gw, _ in g])
    print("%-16s：第1层 %.3e，最后一层 %.3e，末/首 = %.2e"
          % (name, profiles[name][0], profiles[name][-1],
             profiles[name][-1] / profiles[name][0]))

# ----------------------------------------------------------------------
# 2) 训练：Post-LN 固定 α=1 vs α 线性斜坡 vs Pre-LN
# ----------------------------------------------------------------------
def train(mode, ramp=None, steps=300, lr=0.02):
    p = init_params()
    losses = []
    for t in range(steps):
        alpha = 1.0 if ramp is None else min(1.0, (t + 1) / ramp)
        loss, c = forward(p, mode, alpha)
        losses.append(loss)
        g = backward(p, c, alpha)
        p = [(W - lr * gW, b - lr * gb) for (W, b), (gW, gb) in zip(p, g)]
        if not np.isfinite(loss):
            losses.extend([loss] * (steps - len(losses)))
            break
    return losses

loss_post = train("post")
loss_ramp = train("post", ramp=150)
loss_pre = train("pre")
print("\n=== 300 步训练损失 ===")
print("Post-LN α=1 ：初值 %.4f -> 末值 %.4f（最小 %.4f）"
      % (loss_post[0], loss_post[-1], np.nanmin(loss_post)))
print("Post-LN α 斜坡：初值 %.4f -> 末值 %.4f（最小 %.4f）"
      % (loss_ramp[0], loss_ramp[-1], np.nanmin(loss_ramp)))
print("Pre-LN α=1  ：初值 %.4f -> 末值 %.4f（最小 %.4f）"
      % (loss_pre[0], loss_pre[-1], np.nanmin(loss_pre)))

# ----------------------------------------------------------------------
# 3) 参数量与归一化代价
# ----------------------------------------------------------------------
d_model = 768
bias_per_layer = 4 * d_model + 2 * (4 * d_model) + 2 * d_model   # attn + FFN + 两处 LN 的 beta
params_per_layer = 12 * d_model ** 2
print("\n=== 结构简化的账本（d=768）===")
print("每层去掉的 bias 参数约为 %.1f%%（%.0f / %.0f），"
      "对 FLOPs 的影响远小于 1%%"
      % (100 * bias_per_layer / params_per_layer, bias_per_layer, params_per_layer))

# RMSNorm vs LayerNorm 的数值差别
x = rng.normal(size=(4096, d_model)) + 0.1
ln = (x - x.mean(1, keepdims=True)) / np.sqrt(x.var(1, keepdims=True) + 1e-5)
rms = x / np.sqrt((x ** 2).mean(1, keepdims=True) + 1e-5)
rel = np.abs(ln - rms).max() / np.abs(ln).max()
print("均值偏置 0.1 时，RMSNorm 与 LayerNorm 的最大相对差 = %.4f" % rel)

# ----------------------------------------------------------------------
# 4. 绘图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
for name in profiles:
    axes[0].semilogy(np.arange(1, L + 1), profiles[name], label=name)
axes[0].set_xlabel("层编号（1 = 最靠近输入）")
axes[0].set_ylabel("||dW_l||")
axes[0].set_title("α 越小，逐层梯度越均匀（末/首 0.63 → 1.01）")
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3, which="both")

axes[1].plot(loss_post, label="Post-LN α=1", color="#c53030")
axes[1].plot(loss_ramp, label="Post-LN α 斜坡", color="#2b6cb0")
axes[1].plot(loss_pre, label="Pre-LN", color="#2f855a", ls="--")
axes[1].set_xlabel("训练步数")
axes[1].set_ylabel("MSE 损失")
axes[1].set_yscale("log")
axes[1].set_title("固定 α=1 与 α 斜坡：玩具模型上都能收敛")
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3)

plt.tight_layout()
fig_path = os.path.join(out_dir, "fig_07_13_roformer_v2.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print("\n图已保存：fig_07_13_roformer_v2.png")
