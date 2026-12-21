# -*- coding: utf-8 -*-
"""20.27 前沿进展：Inside vLLM——分页 KV 显存、连续批处理与前缀缓存的系统原理

来源：vLLM Blog, "Inside vLLM: Anatomy of a High-Throughput LLM Inference System",
      2025-09-05
      https://vllm.ai/blog/2025-09-05-anatomy-of-vllm

核心命题：
  vLLM 以 PagedAttention 把 KV cache 分成固定页（类比 OS 虚拟内存）消除碎片，
  continuous batching 按迭代调度提升 GPU 利用率，prefix caching 复用公共前缀。
  这些机制共同把"显存-吞吐-延迟"三角的边界推向外侧。

本脚本数值核验：
  1. PagedAttention 分页 vs 连续分配的显存利用率（内部碎片）；
  2. 连续批处理 vs 静态批处理的吞吐；
  3. prefix caching：共享前缀长度对总计算量的节省。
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
rng = np.random.default_rng(0)

# 1) 分页 vs 连续分配：内部碎片
seq_lens = rng.integers(50, 500, 200)
max_len = 512
cont_alloc = max_len * len(seq_lens)          # 连续分配按最大长度预留
paged = 16 * np.ceil(seq_lens / 16)            # 分页：按页取整
print(f"连续分配总显存={cont_alloc}, 分页={paged.sum()}, 利用率 {paged.sum()/cont_alloc:.3f}")

# 2) 连续批处理：GPU 空闲率
# 静态批：等待批内最长序列
static_idle = np.mean(max_len - seq_lens) / max_len
print(f"静态批空闲比例 {static_idle:.2f}；连续批处理每步只调度活跃请求，空闲接近 0")

# 3) prefix caching 节省
prefix = np.linspace(0, 0.9, 10)  # 共享前缀占比
saved = prefix
print("prefix 共享占比 -> 计算节省:", np.round(saved, 2))

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

ax[0].hist([cont_alloc] * 1, bins=[cont_alloc-1, cont_alloc+1], alpha=0)
ax[0].bar(['连续分配', '分页分配'], [cont_alloc / 1e3, paged.sum() / 1e3])
ax[0].set_ylabel('KV 显存 (×10^3 页单位)')
ax[0].set_title(f'内存利用率 {paged.sum()/cont_alloc:.2f}')
ax[0].grid(alpha=0.3, axis='y')

ax[1].bar(['静态批', '连续批'], [static_idle, 0.05])
ax[1].set_ylabel('GPU 空闲比例')
ax[1].set_title('连续批处理减少空闲')
ax[1].grid(alpha=0.3, axis='y')

ax[2].plot(prefix, saved * 100, 'o-')
ax[2].set_xlabel('共享前缀占比'); ax[2].set_ylabel('计算节省 (%)')
ax[2].set_title('Prefix Caching 复用公共前缀')
ax[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig_07_20_inside_vllm.png'), dpi=150)
plt.close()
print('saved fig_07_20_inside_vllm.png')
