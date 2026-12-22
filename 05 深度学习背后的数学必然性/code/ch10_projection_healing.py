"""10.98 DCT 子空间内的合成行，单坐标翻转实验。阈值与存活标准仅用于演示。
https://bair.berkeley.edu/blog/2026/12/22/hardening-intelligence/"""
import os

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

matplotlib.use("Agg")


def get_chinese_font():
    for name in ["SimHei", "Microsoft YaHei", "SimSun", "Noto Sans CJK SC"]:
        try:
            fp = fm.FontProperties(family=name)
            if os.path.exists(fm.findfont(fp, fallback_to_default=False)):
                return fp
        except Exception:
            pass
    for path in ["C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/msyh.ttc"]:
        if os.path.exists(path):
            return fm.FontProperties(fname=path)
    return fm.FontProperties(family="DejaVu Sans")


cn = get_chinese_font()
plt.rcParams["font.family"] = ["DejaVu Sans", cn.get_name()]
plt.rcParams["axes.unicode_minus"] = False

rng = np.random.default_rng(261222)
OUT = os.path.dirname(os.path.abspath(__file__))

N, k, M = 256, 16, 600
TAU_FLAG, THR, STEEP = 0.005, 0.005, 1000.0


def dct_basis(n, k):
    """DCT-II 正交基 B（n x k），列 l 的频率为 l。"""
    idx = np.arange(n)[:, None]
    l = np.arange(k)[None, :]
    B = np.cos(np.pi * (idx + 0.5) * l / n)
    B[:, 0] *= np.sqrt(1.0 / n)
    B[:, 1:] *= np.sqrt(2.0 / n)
    return B


B = dct_basis(N, k)
P = B @ B.T                                       # 正交投影（对称幂等）

# 单位误差的残差能量恒等式：||(I-P)e_j||^2 = 1 - P_jj
res_energy = np.array([np.sum(((np.eye(N)[j]) - P[:, j]) ** 2) for j in range(N)])
ident_err = np.max(np.abs(res_energy - (1.0 - np.diag(P))))
print("[1] max| ||(I-P)e_j||^2 - (1-P_jj) | = %.2e,   mean P_jj = %.4f (=k/N=%.4f)"
      % (ident_err, np.diag(P).mean(), k / N))
assert ident_err < 1e-10

# ---- 数据：低秩子空间内的行（系数谱按 1/(1+l) 衰减）----
coef = rng.standard_normal((M, k)) / (1.0 + np.arange(k))[None, :]
T0 = coef @ B.T
row_norm = np.linalg.norm(T0, axis=1)


def quant_dequant(rows):
    scale = np.max(np.abs(rows), axis=1, keepdims=True) / 127.0
    q = np.clip(np.round(rows / np.maximum(scale, 1e-12)), -127, 127).astype(np.int16)
    return q, scale.squeeze(1)


def syndrome(t):
    rec = t @ P.T
    peak = np.max(np.abs(t), axis=1, keepdims=True)
    return (t - rec) ** 2 / (peak ** 2 + 1e-12)


def detect(s):
    mx, mn = s.max(axis=1), s.mean(axis=1)
    f = (mx > TAU_FLAG) & (mx > 2.0 * mn + 1e-12)
    sig = 1.0 / (1.0 + np.exp(-np.clip(STEEP * (s - THR), -60, 60)))
    return f, sig * f[:, None]


def heal(t, alpha):
    t_clean = t * (1.0 - alpha)
    t_rec2 = t_clean @ P.T
    return t_clean + t_rec2 * alpha


# ---- [2] 检测：干净 vs 位翻转 ----
Q0, sc0 = quant_dequant(T0)
Tq = Q0.astype(np.float64) * sc0[:, None]        # 干净（量化后）行
s_clean = syndrome(Tq)
f_clean, _ = detect(s_clean)
print("[2] 干净行触发率 = %.1f%%   (max/mean 中位数 = %.2f)"
      % (100 * f_clean.mean(), np.median(s_clean.max(1) / s_clean.mean(1))))

# 实际 int8 位翻转：对每行随机选 1 个坐标，异或 1 位
j_dmg = rng.integers(0, N, M)
bits = np.arange(0, 7)
flag_by_bit = []
ratio_by_bit = []
healed_err_by_bit = []
naive_err_by_bit = []
raw_err_by_bit = []

for b in bits:
    mask = 1 << b
    Qd = Q0.copy()
    Qd[np.arange(M), j_dmg] = (Qd[np.arange(M), j_dmg] ^ mask).astype(np.int16)
    # int8 补码截断到 [-127,127] 只影响符号位，这里 bit<=6 不触及符号位
    Td = Qd.astype(np.float64) * sc0[:, None]
    s_d = syndrome(Td)
    f_d, alpha = detect(s_d)
    flag_by_bit.append(f_d.mean())
    ratio_by_bit.append(np.median(s_d.max(1) / (s_d.mean(1) + 1e-30)))
    Th = heal(Td, alpha)
    rel = lambda A, Bm: np.linalg.norm(A - Bm, axis=1) / row_norm
    raw_err_by_bit.append(rel(Td, T0).mean())
    naive_err_by_bit.append(rel(Td @ P.T, T0).mean())
    healed_err_by_bit.append(rel(Th, T0).mean())

flag_by_bit = np.array(flag_by_bit)
ratio_by_bit = np.array(ratio_by_bit)
raw_err_by_bit = np.array(raw_err_by_bit)
naive_err_by_bit = np.array(naive_err_by_bit)
healed_err_by_bit = np.array(healed_err_by_bit)
print("[2] 位翻转 b -> 触发率:", np.round(flag_by_bit, 3))
print("[2] 位翻转 b -> max/mean 中位数:", np.round(ratio_by_bit, 1))

# 单点损伤的理论比值：N(1-P_jj)
theory_ratio = N * (1 - np.diag(P).mean())
print("[2] 单点损伤理论 max/mean ≈ N(1-P_jj) = %.1f" % theory_ratio)

# ---- [3] b=6（跳变约为峰值的 64/127 ≈ 0.5）为例比较三种处理 ----
b = 6
Qd = Q0.copy()
Qd[np.arange(M), j_dmg] = (Qd[np.arange(M), j_dmg] ^ (1 << b)).astype(np.int16)
Td = Qd.astype(np.float64) * sc0[:, None]
s_d = syndrome(Td)
f_d, alpha = detect(s_d)
Th = heal(Td, alpha)
rel_raw = np.linalg.norm(Td - T0, axis=1) / row_norm
rel_naive = np.linalg.norm(Td @ P.T - T0, axis=1) / row_norm
rel_heal = np.linalg.norm(Th - T0, axis=1) / row_norm
print("[3] 平均相对误差  b=6: raw=%.4f  naive-proj=%.4f  healed=%.4f"
      % (rel_raw.mean(), rel_naive.mean(), rel_heal.mean()))
print("[3] 触发率 = %.3f" % f_d.mean())

# 存活率：自定义阈值，非论文硬件存活率
thr_surv = 0.05
surv_raw = (rel_raw < thr_surv).mean()
surv_heal = (rel_heal < thr_surv).mean()
print("[4] 存活率(rel<5%%) raw=%.1f%%  healed=%.1f%%  (×%.2f)"
      % (100 * surv_raw, 100 * surv_heal, surv_heal / max(surv_raw, 1e-9)))

# ---- 画图 ----
fig, axes = plt.subplots(2, 2, figsize=(12.5, 9))
ax = axes[0, 0]
example = np.argmax(f_d)
ax.semilogy(np.arange(N), s_d[example] + 1e-10, lw=1.0, color="#c0392b")
ax.axhline(TAU_FLAG, ls="--", color="grey", lw=1)
ax.set_xlabel("坐标 i")
ax.set_ylabel("syndrome $s_i$ (log)")
ax.set_title("单坐标位翻转：syndrome 在受损坐标处成尖峰\nmax/mean = %.0f（理论 ≈ %.0f）"
             % (s_d[example].max() / (s_d[example].mean() + 1e-30), theory_ratio))
ax.annotate("受损坐标", xy=(j_dmg[example], s_d[example].max()),
            xytext=(j_dmg[example] + 24, s_d[example].max() * 0.3),
            arrowprops=dict(arrowstyle="->", color="k"), fontsize=9)

ax = axes[0, 1]
ax.plot(bits, 100 * flag_by_bit, "o-", color="#c0392b", label="位翻转行")
ax.axhline(100 * f_clean.mean(), ls=":", color="#2c3e50", label="干净行")
ax.set_xlabel("被翻转的 int8 位 b（跳变 ∝ 2^b/127）")
ax.set_ylabel("触发率 (%)")
ax.set_title("检测：小跳变低于阈值，大跳变被触发")
ax.set_xticks(bits)
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1, 0]
x = np.arange(len(bits))
w = 0.27
ax.plot(bits, 100 * raw_err_by_bit, "s--", color="#7f8c8d", label="不修复（原始受损）")
ax.plot(bits, 100 * naive_err_by_bit, "^-", color="#e67e22", label="直接投影 P t（涂抹）")
ax.plot(bits, 100 * healed_err_by_bit, "o-", color="#27ae60", label="Projection Healing")
ax.set_xlabel("被翻转的 int8 位 b")
ax.set_ylabel("平均相对误差 (%)")
ax.set_title("不同翻转位下的三种处理方式")
ax.set_xticks(bits)
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1, 1]
err_naive = np.abs((Td @ P.T) - T0)
err_heal = np.abs(Th - T0)
order = np.argsort(-err_naive[example])[:40]
ax.bar(np.arange(40), err_naive[example][order], color="#e67e22", label="直接投影")
ax.bar(np.arange(40), err_heal[example][order], color="#27ae60", label="Projection Healing")
ax.set_xlabel("误差最大的 40 个坐标")
ax.set_ylabel("绝对误差 |t'_i - t0_i|")
ax.set_title("误差的涂抹：直接投影把损伤扩散到多坐标")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

plt.tight_layout()
out = os.path.join(OUT, "fig_05_10_projection_healing.png")
plt.savefig(out, dpi=130, bbox_inches="tight")
print("[OK] 图已保存：", os.path.basename(out))

# 可复现断言
assert f_clean.mean() < 0.05, "干净行不应大量触发"
assert flag_by_bit[6] > 0.95, "大跳变应被检测"
assert rel_heal.mean() < rel_naive.mean() < rel_raw.mean(), "修复应优于直接投影优于不修复"
assert surv_heal > 2.0 * surv_raw, "存活率应显著提升"
