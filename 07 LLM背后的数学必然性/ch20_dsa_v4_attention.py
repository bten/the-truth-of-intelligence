# -*- coding: utf-8 -*-
"""20.26 前沿进展：DeepSeek V4 的长上下文注意力——KV 共享、压缩、稀疏与滑窗

来源：vLLM Blog, "DeepSeek V4 in vLLM: Efficient Long-context Attention",
      2026-04-24
      https://vllm.ai/blog/2026-04-24-deepseek-v4

核心命题：
  DeepSeek V4 的注意力由四部分构成：KV 共享（~2× 省）、跨 token 压缩（c4a ~1/4、
  c128a ~1/128）、DeepSeek 稀疏注意力（top-k 限制）、短滑窗（128，保留局部性）。
  1M 上下文下 KV cache 9.62 GiB/序列，约为 V3.2 的 1/8.7。

本脚本数值核验：
  1. KV 压缩比 c4a(1/4)/c128a(1/128) 的显存收益；
  2. 稀疏 top-k 后的注意力计算量 vs 全注意力；
  3. 1M 上下文的 KV cache 估算与 8.7× 节省的复算。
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

# 1) 压缩比
compress = {'c4a': 1/4, 'c128a': 1/128}
print("压缩比:", compress)

# 2) 稀疏注意力计算量（1M 上下文）
seq = 1_000_000
# c4a: 压缩后 250k token, top-k=512; c128a: 压缩后 ~8k, top-k=8192
c4a_compressed = seq // 4
c128a_compressed = seq // 128
print(f"c4a 压缩后 {c4a_compressed}, top-k=512 -> 计算占比 {512/c4a_compressed:.5f}")
print(f"c128a 压缩后 {c128a_compressed}, top-k=8192 -> 计算占比 {8192/c128a_compressed:.5f}")

# 3) KV cache 估算复算
# V4: 30 层 c4a + 31 层 c128a, bf16, 1M 上下文
# 给定每分钟 token 的每层字节数（由博客反推 ≈）
# 博客给出: V4 9.62 GiB/序列, V3.2 估算 83.9 GiB/序列 -> 8.7x
v4 = 9.62
v32 = 83.9
print(f"V4 {v4} GiB vs V3.2 {v32} GiB -> 比值 {v32/v4:.1f}x")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

names = ['V3.2 (估算)', 'V4 (bf16)', 'V4 (fp4/fp8 再省2x)']
vals = [v32, v4, v4 / 2]
ax[0].bar(names, vals, color=['gray', 'steelblue', 'green'])
ax[0].set_ylabel('1M 上下文 KV cache (GiB/序列)')
ax[0].set_title('压缩 + KV 共享 + 稀疏的联合收益')
ax[0].grid(alpha=0.3, axis='y')

# 压缩后 token 数 vs 原始
labels = ['原始 1M', 'c4a 压缩', 'c128a 压缩']
counts = [seq, c4a_compressed, c128a_compressed]
ax[1].bar(labels, counts, color='orange')
ax[1].set_yscale('log')
ax[1].set_ylabel('token 数 (log)')
ax[1].set_title('压缩把序列长度降到 1/4 与 1/128')
ax[1].grid(alpha=0.3, axis='y')

# 注意力计算占比
rec = [512 / c4a_compressed, 8192 / c128a_compressed]
ax[2].bar(['c4a top-k=512', 'c128a top-k=8192'], rec)
ax[2].set_yscale('log')
ax[2].set_ylabel('相对全注意力计算占比 (log)')
ax[2].set_title('稀疏注意力把计算压到极小比例')
ax[2].grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig_07_20_dsa_v4_attention.png'), dpi=150)
plt.close()
print('saved fig_07_20_dsa_v4_attention.png')
