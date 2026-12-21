"""第21章 21.1：无损输入——连续密度拟合的困难与离散化信息预算

实验内容：
1. 用单峰高斯拟合双峰分布，量化"高斯能归一化但不能拟合任意分布"的代价；
2. 用均匀量化展示重构误差与码本大小的关系（误差 ~ 1/V^2）；
3. 核对 64x64x3 图像无损离散化所需的词表大小。
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm


def get_chinese_font():
    for name in ["SimHei", "Microsoft YaHei", "SimSun", "Noto Sans CJK SC"]:
        try:
            fp = fm.FontProperties(family=name)
            path = fm.findfont(fp)
            if path and os.path.exists(path):
                return fp
        except Exception:
            continue
    for path in ["C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/msyh.ttc"]:
        if os.path.exists(path):
            return fm.FontProperties(fname=path)
    return fm.FontProperties(family="DejaVu Sans")


font = get_chinese_font()
plt.rcParams["font.sans-serif"] = [font.get_name(), "DejaVu Sans"]
plt.rcParams["mathtext.fontset"] = "dejavusans"
plt.rcParams["axes.unicode_minus"] = False
_trapz = getattr(np, "trapezoid", None)
if _trapz is None:
    _trapz = np.trapz

rng = np.random.default_rng(0)


def normal_pdf(x, mu, sigma):
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))


def mixture_pdf(x, a):
    return 0.5 * normal_pdf(x, -a, 1.0) + 0.5 * normal_pdf(x, a, 1.0)


def kl_single_gaussian(a, x):
    """KL(q || p)，q 为双峰混合，p 为同均值同方差的单峰高斯。"""
    q = mixture_pdf(x, a)
    p = normal_pdf(x, 0.0, np.sqrt(1.0 + a * a))
    mask = q > 1e-300
    return _trapz(q[mask] * (np.log(q[mask]) - np.log(p[mask])), x[mask])


grid = np.linspace(-12.0, 12.0, 6001)
separations = [0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0]
kl_values = [kl_single_gaussian(a, grid) for a in separations]

# ---------- 量化误差与码本大小 ----------
V_list = np.array([2 ** 4, 2 ** 5, 2 ** 6, 2 ** 8, 2 ** 10, 2 ** 12, 2 ** 14,
                   2 ** 16, 2 ** 18, 2 ** 20])
R = 4.0  # 量化范围 [-R, R]
samples = rng.normal(0.0, 1.0, 400000)
samples = samples[np.abs(samples) < R]
mse_empirical, mse_theory = [], []
for V in V_list:
    delta = 2 * R / V
    levels = -R + delta / 2 + delta * np.arange(V)
    idx = np.clip(((samples + R) / delta).astype(int), 0, V - 1)
    recon = levels[idx]
    mse_empirical.append(np.mean((samples - recon) ** 2))
    mse_theory.append(delta ** 2 / 12.0)
mse_empirical = np.array(mse_empirical)
mse_theory = np.array(mse_theory)

# ---------- 无损离散化的信息预算 ----------
a_demo = 3.0
H_bits = 64 * 64 * 3 * 3          # ImageNet-64 约 3 bit/字节
for L in [1024, 256]:
    b = H_bits / L
    print(f"L={L}: 每个 token 至少 log2(V) >= {b:.0f} bit, "
          f"V >= 2^{b:.0f} = {2.0 ** b:.2e}")
b_vq = 13
retained = 1024 * b_vq / H_bits
print(f"VQ 典型码本 2^13=8192: 1024 token 最多 {1024 * b_vq} bit，"
      f"仅覆盖 {H_bits} bit 的 {retained * 100:.1f}%")
print("单峰高斯拟合双峰分布的 KL（nats）：")
for a, kl in zip(separations, kl_values):
    print(f"  a={a:>3.1f}: KL={kl:.4f}  （渐近 log(a/2)={np.log(a / 2):.4f}）")
q_demo = mixture_pdf(grid, a_demo)
p_demo = normal_pdf(grid, 0.0, np.sqrt(1 + a_demo ** 2))
ce_single = -_trapz(q_demo * np.log(p_demo), grid)
ce_true = -_trapz(q_demo * np.log(q_demo), grid)
print(f"a=3 时每维 NLL：单峰高斯 {ce_single:.4f} nats，"
      f"双组分混合 {ce_true:.4f} nats，差距 {ce_single - ce_true:.4f} nats")
print(f"量化 MSE: V=256 实测 {mse_empirical[V_list.tolist().index(256)]:.6f}, "
      f"理论 Δ^2/12={mse_theory[V_list.tolist().index(256)]:.6f}")
print(f"量化 MSE: V=65536 实测 {mse_empirical[V_list.tolist().index(65536)]:.3e}, "
      f"理论 {mse_theory[V_list.tolist().index(65536)]:.3e}")

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

data = np.concatenate([rng.normal(-a_demo, 1.0, 60000),
                       rng.normal(a_demo, 1.0, 60000)])
axes[0].hist(data, bins=160, range=(-10, 10), density=True,
             color="#b8c9e0", label="样本直方图")
axes[0].plot(grid, mixture_pdf(grid, a_demo), "k--", lw=2, label="真实双峰密度")
axes[0].plot(grid, normal_pdf(grid, 0.0, np.sqrt(1 + a_demo ** 2)), "r-",
             lw=2, label="最佳单峰高斯")
axes[0].set_xlim(-10, 10)
axes[0].set_xlabel("x", fontproperties=font)
axes[0].set_ylabel("密度", fontproperties=font)
axes[0].set_title("连续密度：单峰拟合不了双峰", fontproperties=font)
axes[0].legend(prop=font)
axes[0].grid(alpha=0.25)

axes[1].plot(separations, kl_values, "o-", color="#2c6fbb", lw=2,
             label="单峰高斯 KL")
axes[1].plot(separations, [max(np.log(a / 2), 0) for a in separations], "r--",
             lw=1.5, label="渐近线 log(a/2)")
axes[1].set_xlabel("双峰间距 a", fontproperties=font)
axes[1].set_ylabel("KL(q||p) / nats", fontproperties=font)
axes[1].set_title("拟合误差随间距对数增长", fontproperties=font)
axes[1].legend(prop=font)
axes[1].grid(alpha=0.25)

axes[2].loglog(V_list, mse_empirical, "o", color="#2c6fbb", label="实测量化 MSE")
axes[2].loglog(V_list, mse_theory, "r--", lw=2, label="理论 Δ^2/12")
axes[2].axvline(2 ** 13, color="gray", ls=":", lw=1.5)
axes[2].text(2 ** 13 * 1.15, mse_theory[0] * 0.2, "VQ 典型码本 8192",
             fontproperties=font, color="gray")
axes[2].set_xlabel("码本大小 V", fontproperties=font)
axes[2].set_ylabel("重构均方误差", fontproperties=font)
axes[2].set_title("量化误差 ∝ 1/V^2", fontproperties=font)
axes[2].legend(prop=font)
axes[2].grid(alpha=0.25, which="both")

plt.tight_layout()
out = "fig_07_21_multimodal_lossless.png"
if os.path.exists(out):
    os.remove(out)
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"图表已保存至 {out}")
