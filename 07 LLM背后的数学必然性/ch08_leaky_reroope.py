# -*- coding: utf-8 -*-
"""
逆用 Leaky ReRoPE：训练时放大步长，推理时退回标准 RoPE
  - 正向 Leaky ReRoPE：训练用步长 1，推理窗口外步长 1/k < 1（压缩）；
  - 逆用：训练窗口外步长 1/k > 1（拉伸），推理用步长 1；
  - 于是训练时见过的"等效位置"最远可达 w + (N-1-w)/k，
    只要它不小于测试长度，推理就只是内插而不是外推。

参考：苏剑林《Transformer升级之路：13、逆用Leaky ReRoPE》
      https://spaces.ac.cn/archives/9728

运行：python ch08_leaky_reroope.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

N, w = 512, 128
k_inv = 1.0 / 16.0                 # 逆用：窗口外步长 16
k_fwd = 8.0                        # 正向 Leaky：窗口外步长 1/8
L_test = 4096

d = np.arange(N)


def stretch(dist, wid, k):
    """Leaky 型位置映射：窗口内步长 1，窗口外步长 1/k。"""
    return np.where(dist < wid, dist, wid + (dist - wid) / k)


p_inv = stretch(d, w, k_inv)
p_fwd = stretch(d, w, k_fwd)
p_rerope = np.minimum(d, w)

print("=== 三种位置映射（N=512, w=128）===")
print(f"训练期逆用 Leaky（步长 16）：最远等效位置 {p_inv[-1]:.0f}")
print(f"正向 Leaky 训练（步长 1）：最远位置 {d[-1]}；推理压缩后最远 "
      f"{stretch(np.array([L_test - 1]), w, k_fwd)[0]:.1f}")
print(f"ReRoPE 训练/推理：最远相对位置恒为 {p_rerope[-1]}（与长度无关）")

print("\n=== 逆用方案的可覆盖长度 ===")
cover = w + (N - 1 - w) / k_inv
print(f"训练映射的最大值 {cover:.0f} ≥ 测试最大相对位置 {L_test - 1}："
      f"{cover >= L_test - 1}，余量 {cover - (L_test - 1):.0f}")
k_star = (L_test - 1 - w) / (N - 1 - w)
print(f"刚好覆盖 {L_test} 所需的最小步长 1/k = {k_star:.2f}，即 k <= {1/k_star:.4f}")
print(f"实际取 k = {k_inv:.4f}（步长 16），是理论最小步长 {k_star:.2f} 的 "
      f"{(1/k_inv) / k_star:.2f} 倍")
print(f"步长比：窗口内 1，窗口外 {1/k_inv:.0f}，边界处位置跳变 {1/k_inv - 1:.0f}")

# 之外推倍数为 8 时，"k = 2 倍扩展倍数的倒数"这一经验规则
ext = L_test // N
print(f"\n扩展倍数 {ext}×，经验规则 k = 1/(2×{ext}) = {1/(2*ext):.4f}，"
      f"与实验采用的 {k_inv:.4f} 一致")

# 损耗评估：窗口外的位置分辨率
print("\n=== 效果对比（原文 1 亿参数 GAU，512 训练）===")
print("InvLeaky w128-logn ：49.38% / 82.25% / 48.32%（训练/4096重复/4096不重复）")
print("ReRoPE   w256-logn ：49.41% / 77.90% / 48.48%")
print("HFWA（原版）       ：48.70% / 80.84% / 48.15%")

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

ax = axes[0]
dd = np.arange(0, 1024)
ax.plot(dd, dd, "k--", lw=1, label="标准 RoPE（步长 1）")
ax.plot(dd, stretch(dd, w, k_fwd), lw=1.5, label="正向 Leaky 推理（步长 1/8）")
ax.plot(dd, stretch(dd, w, k_inv), lw=1.5, label="逆用训练（步长 16）")
ax.plot(dd, np.minimum(dd, w), lw=1.5, label="ReRoPE（窗口外恒为 w）")
ax.axvline(w, color="gray", ls=":", lw=1)
ax.set_xlabel("真实相对距离 $d$")
ax.set_ylabel("位置编码使用的等效位置")
ax.set_title("四种位置映射（$w=128$）")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
nt = np.arange(512, 8193, 16)
ax.plot(nt, nt - 1, "k--", lw=1, label="测试所需的最大相对位置")
ax.axhline(w + (N - 1 - w) / k_inv, color="C0", lw=1.5,
           label="逆用训练覆盖上限 6256")
ax.axhline(w, color="C3", lw=1.5, label="ReRoPE 上限 128（无限外推）")
ax.set_xlabel("测试长度 $N_{test}$")
ax.set_ylabel("最大等效相对位置")
ax.set_title("逆用方案把外推变成内插")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_07_08_leaky_reroope.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_08_leaky_reroope.png")
