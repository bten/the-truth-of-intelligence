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

def sinusoidal_pe(max_len, d_model):
    PE = np.zeros((max_len, d_model))
    pos = np.arange(max_len).reshape(-1, 1)
    div = np.exp(np.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
    PE[:, 0::2] = np.sin(pos * div)
    PE[:, 1::2] = np.cos(pos * div)
    return PE

def rope_rotate(x, pos, base=10000):
    d = len(x)
    result = np.zeros_like(x)
    for i in range(0, d, 2):
        theta = pos / (base ** (i / d))
        result[i] = x[i] * np.cos(theta) - x[i+1] * np.sin(theta)
        result[i+1] = x[i] * np.sin(theta) + x[i+1] * np.cos(theta)
    return result

PE = sinusoidal_pe(50, 64)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

im = axes[0].imshow(PE, cmap='RdBu', aspect='auto', vmin=-1, vmax=1)
axes[0].set_xlabel('编码维度 i', fontproperties=chinese_font)
axes[0].set_ylabel('位置 pos', fontproperties=chinese_font)
axes[0].set_title('正弦位置编码热力图（高频维度变化快，低频维度变化慢）', fontproperties=chinese_font)
plt.colorbar(im, ax=axes[0])

np.random.seed(42)
d = 8
q = np.random.randn(d)
k = np.random.randn(d)

rel_distances = []
inner_products = []
for pq, pk in [(0, 3), (10, 13), (100, 103), (1000, 1003), (5000, 5003)]:
    ip = np.dot(rope_rotate(q, pq), rope_rotate(k, pk))
    rel_distances.append(pk - pq)
    inner_products.append(ip)
    print(f"pos_q={pq:4d}, pos_k={pk:4d}, 相对距离={pk-pq}, 内积={ip:.6f}")

axes[1].plot(rel_distances, inner_products, 'bo-', markersize=8, linewidth=2)
axes[1].set_xlabel('相对距离 (pk - pq)', fontproperties=chinese_font)
axes[1].set_ylabel('内积值', fontproperties=chinese_font)
axes[1].set_title('RoPE 内积只依赖相对位置（同一相对距离内积相同）', fontproperties=chinese_font)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
output_path = 'fig_07_08_01.png'
if os.path.exists(output_path):
    os.remove(output_path)
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"\n图表已保存至 {output_path}")
plt.show()