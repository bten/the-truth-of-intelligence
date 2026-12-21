import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os

def get_chinese_font():
    font_candidates = ['SimHei', 'Microsoft YaHei', 'SimSun', 'Noto Sans CJK SC', 'Source Han Sans SC', 'WenQuanYi Micro Hei']
    for name in font_candidates:
        try:
            fp = fm.FontProperties(family=name)
            actual_font = fm.findfont(fp)
            if actual_font and os.path.exists(actual_font):
                print(f"成功加载中文字体: {name} -> {actual_font}")
                return fp
        except Exception as e:
            continue
    
    import sys
    if sys.platform.startswith('win'):
        win_font_paths = ['C:/Windows/Fonts/simhei.ttf', 'C:/Windows/Fonts/msyh.ttc', 'C:/Windows/Fonts/simsun.ttc']
        for path in win_font_paths:
            if os.path.exists(path):
                fp = fm.FontProperties(fname=path)
                print(f"成功加载中文字体文件: {path}")
                return fp
    
    print("警告：未找到中文字体，使用默认字体")
    return fm.FontProperties(family='DejaVu Sans')

chinese_font = get_chinese_font()
plt.rcParams['font.sans-serif'] = [chinese_font.get_name(), 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

def standard_attention(Q, K, V):
    n, d = Q.shape
    scores = Q @ K.T / np.sqrt(d)
    scores -= scores.max(axis=-1, keepdims=True)
    A = np.exp(scores)
    A /= A.sum(axis=-1, keepdims=True)
    return A @ V

def attention_with_kv_cache(Q_new, K_cache, V_cache, K_new, V_new):
    K_all = np.vstack([K_cache, K_new])
    V_all = np.vstack([V_cache, V_new])
    d = Q_new.shape[-1]
    scores = Q_new @ K_all.T / np.sqrt(d)
    scores -= scores.max(axis=-1, keepdims=True)
    A = np.exp(scores); A /= A.sum(axis=-1, keepdims=True)
    return A @ V_all, K_all, V_all

np.random.seed(0)
d = 64
results = {}

for n in [64, 128, 256, 512]:
    Q = np.random.randn(n, d)
    K = np.random.randn(n, d)
    V = np.random.randn(n, d)
    import time
    t0 = time.time()
    for _ in range(10): 
        standard_attention(Q, K, V)
    results[n] = (time.time() - t0) / 10

print("标准 Attention 时间随序列长度的增长：")
for n, t in results.items():
    print(f"  n={n:4d}: {t*1000:.2f} ms（理论比例 {n**2/64**2:.1f}x，实测比例 {t/results[64]:.1f}x）")

n_values = [64, 128, 256, 512, 1024, 2048]
standard_time = [n**2 / 64**2 * results[64] for n in n_values]
kv_cache_time = [n / 64 * results[64] for n in n_values]

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(n_values, standard_time, 'r-', label='无Cache O(n²)', linewidth=2, markersize=8)
axes[0].plot(n_values, kv_cache_time, 'b-', label='有Cache O(n)', linewidth=2, markersize=8)
axes[0].set_xlabel('序列长度 n', fontproperties=chinese_font)
axes[0].set_ylabel('相对时间', fontproperties=chinese_font)
axes[0].set_title('KV Cache 的复杂度降低效果', fontproperties=chinese_font)
axes[0].legend()
axes[0].grid(True, alpha=0.3)

ratios = [st/kt for st, kt in zip(standard_time, kv_cache_time)]
axes[1].plot(n_values, ratios, 'g-', linewidth=2, markersize=8)
axes[1].set_xlabel('序列长度 n', fontproperties=chinese_font)
axes[1].set_ylabel('加速比（无Cache / 有Cache）', fontproperties=chinese_font)
axes[1].set_title('KV Cache 加速比随序列长度增长', fontproperties=chinese_font)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
output_path = 'fig_07_19_01.png'
if os.path.exists(output_path):
    os.remove(output_path)
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"\n图表已保存至 {output_path}")
plt.show()