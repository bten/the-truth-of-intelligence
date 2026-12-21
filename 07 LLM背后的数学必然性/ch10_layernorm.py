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

def layer_norm(x, eps=1e-5):
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps)

np.random.seed(42)
batch_size, seq_len, d_model = 4, 10, 32

X = np.random.randn(batch_size, seq_len, d_model) * 2 + 3

X_norm = layer_norm(X)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].hist(X.flatten(), bins=50, alpha=0.7, color='blue', label='归一化前')
axes[0].hist(X_norm.flatten(), bins=50, alpha=0.7, color='red', label='归一化后')
axes[0].set_title('LayerNorm 前后分布对比', fontproperties=chinese_font)
axes[0].set_xlabel('值', fontproperties=chinese_font)
axes[0].set_ylabel('频率', fontproperties=chinese_font)
axes[0].legend()
axes[0].grid(True, alpha=0.3)

means_before = np.mean(X, axis=-1).flatten()
vars_before = np.var(X, axis=-1).flatten()
means_after = np.mean(X_norm, axis=-1).flatten()
vars_after = np.var(X_norm, axis=-1).flatten()

print(f"归一化前 - 均值范围: [{means_before.min():.3f}, {means_before.max():.3f}], 方差范围: [{vars_before.min():.3f}, {vars_before.max():.3f}]")
print(f"归一化后 - 均值范围: [{means_after.min():.3f}, {means_after.max():.3f}], 方差范围: [{vars_after.min():.3f}, {vars_after.max():.3f}]")

x = np.arange(len(means_before))
width = 0.35
axes[1].bar(x - width/2, means_before, width, label='归一化前均值', alpha=0.7)
axes[1].bar(x + width/2, vars_before, width, label='归一化前方差', alpha=0.7)
axes[1].axhline(y=0, color='black', linewidth=1)
axes[1].axhline(y=1, color='red', linestyle='--', label='归一化后目标')
axes[1].set_title('LayerNorm 对各位置统计量的统一化', fontproperties=chinese_font)
axes[1].set_xlabel('位置索引', fontproperties=chinese_font)
axes[1].set_ylabel('值', fontproperties=chinese_font)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
output_path = 'fig_07_10_01.png'
if os.path.exists(output_path):
    os.remove(output_path)
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"\n图表已保存至 {output_path}")
plt.show()