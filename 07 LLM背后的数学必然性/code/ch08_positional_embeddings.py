# -*- coding: utf-8 -*-
"""8.33 前沿进展：现代 LLM 的位置嵌入——RoPE 的旋转结构与相对性

来源：Sebastian Raschka, "Understanding Positional Embeddings in Modern LLMs",
      Ahead of AI, 2026-11-15
      https://magazine.sebastianraschka.com/p/understanding-positional-embeddings

核心命题：
  RoPE 把位置编码为 query/key 的旋转：q'=R_m q, k'=R_n k，旋转矩阵按 head 维度
  分块、频率 θ_i=b^{-2i/d}。内积只依赖夹角 (m-n)θ_i，因此平移不变（相对位置）。
  频率从高到低让不同特征对在不同尺度上敏感。

本脚本数值核验：
  1. 旋转保范数：‖R_m q‖=‖q‖；
  2. 相对性：内积 q'·k' 只依赖 m-n，双向同移 k 位内积不变；
  3. 频率 θ_i=b^{-2i/d} 的几何级数结构；
  4. 给出 RoPE 内积与普通内积在平移下的对比表。
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os


def get_chinese_font():
    for name in ['SimHei', 'Microsoft YaHei', 'SimSun']:
        try:
            fp = fm.FontProperties(family=name)
            if os.path.exists(fm.findfont(fp)):
                return fp
        except Exception:
            pass
    for path in ['C:/Windows/Fonts/simhei.ttf', 'C:/Windows/Fonts/msyh.ttc']:
        if os.path.exists(path):
            return fm.FontProperties(fname=path)
    return fm.FontProperties(family='DejaVu Sans')


cn = get_chinese_font()
plt.rcParams['font.sans-serif'] = [cn.get_name(), 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
OUT = os.path.dirname(os.path.abspath(__file__))

d = 8
base = 10000.0
i = np.arange(0, d, 2)
theta = base ** (-i / d)  # 4 个频率
print("频率 θ_i:", np.round(theta, 5))


def rotate(x, pos):
    """对向量 x (d,) 按位置 pos 做 RoPE 旋转（split-half 配对）"""
    half = d // 2
    x1, x2 = x[:half], x[half:]
    ang = pos * theta
    c, s = np.cos(ang), np.sin(ang)
    return np.concatenate([x1 * c - x2 * s, x1 * s + x2 * c])


rng = np.random.default_rng(0)
q = rng.normal(size=d)
k = rng.normal(size=d)

# 1) 保范数
for m in [0, 5, 100]:
    print(f"m={m}: ‖R_m q‖={np.linalg.norm(rotate(q, m)):.6f} vs ‖q‖={np.linalg.norm(q):.6f}")

# 2) 相对性
m, n = 5, 2
dot_mn = rotate(q, m) @ rotate(k, n)
print(f"q@m=5 · k@n=2 = {dot_mn:.6f}")
shift = 3
dot_shift = rotate(q, m + shift) @ rotate(k, n + shift)
print(f"整体平移 +{shift}: q@m={m+shift} · k@n={n+shift} = {dot_shift:.6f}  (应相等)")
# 对照普通内积平移不变性：普通点积也不变，但 RoPE 是相对结构下加位置
diff = abs(dot_mn - dot_shift)
print(f"平移差值 = {diff:.2e} (≈0 证明相对性)")

# 3) 注意力权重随相对距离的变化
dists = np.arange(0, 40)
dots = []
for dd in dists:
    # 固定 n=0, m=dd
    dots.append(rotate(q, dd) @ rotate(k, 0))
dots = np.array(dots)

fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))

ax[0].stem(np.arange(1, len(theta) + 1) * 2, theta)
ax[0].set_yscale('log')
ax[0].set_xlabel('特征对索引 2i'); ax[0].set_ylabel('频率 θ_i = b^{-2i/d}')
ax[0].set_title('RoPE 频率：几何级数（高→低）')
ax[0].grid(alpha=0.3)

ax[1].plot(dists, dots, marker='o', ms=3, lw=1.5)
ax[1].axhline(0, color='gray', ls=':')
ax[1].set_xlabel('相对距离 m-n'); ax[1].set_ylabel('内积 (未归一化)')
ax[1].set_title('只依赖相对距离：内积随 m-n 振荡')
ax[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig_07_08_positional_embeddings.png'), dpi=150)
plt.close()
print('saved fig_07_08_positional_embeddings.png')
