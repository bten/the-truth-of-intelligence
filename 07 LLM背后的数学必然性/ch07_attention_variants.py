# -*- coding: utf-8 -*-
"""7.20 前沿进展：现代 LLM 注意力变体——KV 缓存的必然折中

来源：Sebastian Raschka, "A Visual Guide to Attention Variants in Modern LLMs",
      Ahead of AI, 2026-03-22
      https://magazine.sebastianraschka.com/p/visual-attention-variants

核心命题：
  MHA 每个查询头独享 K/V；GQA 多个查询头共享同一组 K/V（减少头数）；
  MLA 缓存压缩的潜变量再重建（压缩内容）。三者都在"表达力—显存—长上下文成本"
  三角下折中，KV 缓存的每 token 字节数可精确计算。

本脚本数值核验：
  1. KV cache 字节数 = 2 × n_layer × n_kv_head × d_head × seq × bytes；
  2. GQA 共享比 g=4 时 KV 显存约为 MHA 的 1/4；
  3. MLA 的潜维度 d_c 压缩比 d_c/(n_head*d_head) 决定缓存压缩；
  4. 序列越长，GQA/MLA 相对 MHA 的收益越稳定（绝对差值随 seq 线性放大）。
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

n_layer, n_head, d_head, bytes_ = 32, 32, 128, 2  # bf16
seqs = np.array([2048, 8192, 32768, 131072])


def kv_cache_bytes(n_kv_head, d_kv, seq):
    return 2 * n_layer * n_kv_head * d_kv * seq * bytes_


# MHA: n_kv_head = n_head
mha = kv_cache_bytes(n_head, d_head, seqs)
# GQA: 共享比 g=4 -> n_kv_head = n_head/4
gqa = kv_cache_bytes(n_head // 4, d_head, seqs)
# MQA: n_kv_head = 1
mqa = kv_cache_bytes(1, d_head, seqs)

print("每 token KV 字节 (per layer 2 x head x d_head x bytes):")
print("MHA :", np.round(mha / seqs / 1e6, 3), "MB/1k? (按 seq 展示)")
print("GQA(g=4)/MHA 比值:", np.round(gqa / mha, 3))
print("MQA/MHA 比值    :", np.round(mqa / mha, 3))

# MLA 潜变量压缩：把 n_head*d_head 压到 d_c
d_model_head = n_head * d_head  # 4096
for d_c in [512, 1024]:
    print(f"MLA d_c={d_c}: 缓存压缩比 {d_c/d_model_head:.3f} (约 {d_model_head/d_c:.1f}x)")

fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))

x = np.arange(len(seqs))
w = 0.25
ax[0].bar(x - w, mha / 1e9, w, label='MHA (32 头)')
ax[0].bar(x, gqa / 1e9, w, label='GQA (8 组, g=4)')
ax[0].bar(x + w, mqa / 1e9, w, label='MQA (1 组)')
ax[0].set_xticks(x); ax[0].set_xticklabels(['2K', '8K', '32K', '128K'])
ax[0].set_xlabel('序列长度'); ax[0].set_ylabel('KV 缓存 (GB)')
ax[0].set_title(f'固定 {n_layer} 层、d_head={d_head} 的 KV 缓存')
ax[0].legend(fontsize=9); ax[0].grid(alpha=0.3, axis='y')

groups = ['MHA', 'GQA g=4', 'GQA g=8', 'MQA', 'MLA d_c=512', 'MLA d_c=1024']
ratios = [1.0, 1/4, 1/8, 1/32, 512 / d_model_head, 1024 / d_model_head]
ax[1].barh(groups, ratios, color='steelblue')
ax[1].set_xscale('log')
ax[1].set_xlabel('KV 缓存相对 MHA 的比例 (log)')
ax[1].set_title('各变体的缓存压缩比')
ax[1].grid(alpha=0.3, axis='x')
for i, r in enumerate(ratios):
    ax[1].text(r * 1.1, i, f'{r:.3f}', va='center', fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig_07_07_attention_variants.png'), dpi=150)
plt.close()
print('saved fig_07_07_attention_variants.png')
