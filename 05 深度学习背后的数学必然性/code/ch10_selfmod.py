# -*- coding: utf-8 -*-
"""
SELF-MOD：自调制归一化的条件尺度
比较无条件 BN(常数 γ,β) 与自调制 BN(γ(z),β(z)) 的
雅可比自由度、仿射不变性与跨样本耦合；并对比 AdaIN。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
rng = np.random.RandomState(0)

B, C, L, dz = 16, 3, 8, 4
W1 = rng.randn(C * L, dz) / np.sqrt(dz)
b1 = 0.1 * rng.randn(C * L)
Vg = 0.6 * rng.randn(C, dz)
Vb = 0.6 * rng.randn(C, dz)
Z = rng.randn(B, dz)
GAMMA0 = 1.2 * np.ones((C, 1))
BETA0 = 0.1 * np.ones((C, 1))
AMP_G, AMP_B = 0.5, 0.2


def features(Zin):
    return np.tanh(Zin @ W1.T + b1).reshape(len(Zin), C, L)


def norm_bn(H):
    mu = H.mean(axis=(0, 2), keepdims=True)
    var = H.var(axis=(0, 2), keepdims=True)
    return (H - mu) / np.sqrt(var + 1e-12)


def norm_adain(H):
    mu = H.mean(axis=2, keepdims=True)
    var = H.var(axis=2, keepdims=True)
    return (H - mu) / np.sqrt(var + 1e-12)


def mod_params(Zin, mode):
    if mode == "const":
        return GAMMA0[None] * np.ones((len(Zin), 1, 1)), BETA0[None] * np.ones((len(Zin), 1, 1))
    g = 1.0 + AMP_G * np.tanh(Zin @ Vg.T)[:, :, None]
    b = AMP_B * np.tanh(Zin @ Vb.T)[:, :, None]
    return g, b


def modulate(Hn, Zin, mode):
    g, b = mod_params(Zin, mode)
    return g * Hn + b


def generator(Zin, mode="const", norm="bn"):
    H = features(Zin)
    Hn = norm_bn(H) if norm == "bn" else norm_adain(H)
    return modulate(Hn, Zin, mode)


def jac_z(mode, norm="bn", eps=1e-6):
    """样本 0 的输出对 z 的雅可比，同时拆出特征路径与调制路径。"""
    base = generator(Z, mode, norm)[0].ravel()
    J = np.zeros((C * L, dz))
    Jfeat = np.zeros_like(J)
    Jmod = np.zeros_like(J)
    for j in range(dz):
        Zp = Z.copy(); Zp[0, j] += eps
        J[:, j] = (generator(Zp, mode, norm)[0].ravel() - base) / eps
        # 调制路径：xhat 固定，只让 γ,β 随 z 变
        Hn = (norm_bn(features(Z)) if norm == "bn" else norm_adain(features(Z)))
        y0 = modulate(Hn, Z, mode)[0].ravel()
        y1 = modulate(Hn, Zp, mode)[0].ravel()
        Jmod[:, j] = (y1 - y0) / eps
        Jfeat[:, j] = J[:, j] - Jmod[:, j]
    return J, Jfeat, Jmod


# 1) 调制雅可比的秩
modJ = []
for j in range(dz):
    Zp = Z.copy(); Zp[0, j] += 1e-6
    p0 = np.concatenate([mod_params(Z, "self")[0][0].ravel(),
                         mod_params(Z, "self")[1][0].ravel()])
    p1 = np.concatenate([mod_params(Zp, "self")[0][0].ravel(),
                         mod_params(Zp, "self")[1][0].ravel()])
    modJ.append((p1 - p0) / 1e-6)
modJ = np.array(modJ).T
r_const = 0
sv_mod = np.linalg.svd(modJ, compute_uv=False)
r_self = np.sum(sv_mod > 1e-6 * sv_mod[0])

# 2) 每样本增益的变化
gain_const = mod_params(Z, "const")[0][:, 0, 0]
gain_self = mod_params(Z, "self")[0][:, 0, 0]

# 3) 生成器雅可比的调制份额
Jc, Fc, Mc = jac_z("const")
Js, Fs, Ms = jac_z("self")
share_const = np.linalg.norm(Mc) / np.linalg.norm(Jc)
share_self = np.linalg.norm(Ms) / np.linalg.norm(Js)
sv_const = np.linalg.svd(Jc, compute_uv=False)
sv_self = np.linalg.svd(Js, compute_uv=False)

# 4) 仿射不变性
def affine_change(mode, norm, single=True, s=(1.5, 0.7, 2.0), o=(0.3, -0.2, 0.1)):
    Zf = Z.copy()
    y0 = generator(Zf, mode, norm)
    H = features(Zf).copy()
    for c in range(C):
        H[0, c, :] = s[c] * H[0, c, :] + o[c]
    Hn = norm_bn(H) if norm == "bn" else norm_adain(H)
    y1 = modulate(Hn, Zf, mode)
    return np.max(np.abs(y1 - y0))


# 单样本仿射：AdaIN 不变，BN 因批统计量改变而变
chg_bn_single = affine_change("self", "bn", True)
chg_adain_single = affine_change("self", "adain", True)

# 全局仿射（所有样本同一变换）：两者都不变
def affine_change_all(mode, norm, s=(1.5, 0.7, 2.0), o=(0.3, -0.2, 0.1)):
    y0 = generator(Z, mode, norm)
    H = features(Z).copy()
    for c in range(C):
        H[:, c, :] = s[c] * H[:, c, :] + o[c]
    Hn = norm_bn(H) if norm == "bn" else norm_adain(H)
    y1 = modulate(Hn, Z, mode)
    return np.max(np.abs(y1 - y0))


chg_bn_all = affine_change_all("self", "bn")
chg_adain_all = affine_change_all("self", "adain")

# 5) 跨样本影响：扰动样本 0 的特征，观察样本 1 的输出
def cross_influence(norm):
    Zf = Z.copy()
    y0 = generator(Zf, "self", norm)
    H = features(Zf).copy()
    H[0, 0, 0] += 1e-3
    Hn = norm_bn(H) if norm == "bn" else norm_adain(H)
    y1 = modulate(Hn, Zf, "self")
    return np.max(np.abs(y1[1] - y0[1]))


ci_bn = cross_influence("bn")
ci_adain = cross_influence("adain")

print("=== SELF-MOD 条件尺度 ===")
print("调制雅可比 rank: const=%d self=%d (shape %s)" % (r_const, r_self, modJ.shape))
print("调制雅可比奇异值:", np.round(sv_mod, 6))
print("首通道增益: const std=%.3e  self std=%.6f (range %.4f..%.4f)" %
      (gain_const.std(), gain_self.std(), gain_self.min(), gain_self.max()))
print("生成器雅可比调制份额: const=%.3e  self=%.6f" % (share_const, share_self))
print("奇异值 const:", np.round(sv_const, 4))
print("奇异值 self :", np.round(sv_self, 4))
print()
print("=== 归一化的不变性 ===")
print("单样本信道仿射: BN %.3e  AdaIN %.3e" % (chg_bn_single, chg_adain_single))
print("全批信道仿射  : BN %.3e  AdaIN %.3e" % (chg_bn_all, chg_adain_all))
print("跨样本影响    : BN %.3e  AdaIN %.3e" % (ci_bn, ci_adain))
print("每通道丢弃自由度: BN 2C=%d (批统计)  AdaIN 2C=%d (样本统计)" % (2 * C, 2 * C))

# ---------------- 画图 ----------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

ax = axes[0]
ax.bar(["const", "self"], [0, r_self], color=["C0", "C1"], alpha=0.8)
ax.set_ylabel("rank of d(gamma,beta)/dz"); ax.set_title("条件尺度携带的潜变量自由度")
ax.set_ylim(0, dz + 0.5); ax.grid(alpha=0.3, axis="y")

ax = axes[1]
bins = np.linspace(0.8, 1.6, 20)
ax.hist(gain_const, bins=bins, alpha=0.7, label="const", color="C0")
ax.hist(gain_self, bins=bins, alpha=0.7, label="self-mod", color="C1")
ax.set_xlabel(r"$\gamma_0(z)$"); ax.set_ylabel("样本数")
ax.set_title("逐样本增益是否随 z 变化"); ax.legend(); ax.grid(alpha=0.3)

ax = axes[2]
x = np.arange(len(sv_self))
ax.plot(x, sv_const, "o-", label="const", color="C0")
ax.plot(x, sv_self, "s-", label="self-mod", color="C1")
ax.set_xlabel("奇异值序号"); ax.set_ylabel(r"$\sigma_i(\partial y/\partial z)$")
ax.set_title("生成器局部雅可比的谱"); ax.legend(); ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_05_10_selfmod.png", dpi=150)
print("saved fig_05_10_selfmod.png")
