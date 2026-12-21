import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os
from scipy.stats import norm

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

x = np.linspace(-3, 3, 1000)
relu = lambda x: np.maximum(0, x)
gelu = lambda x: x * norm.cdf(x)
silu = lambda x: x / (1 + np.exp(-x))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

for fn, name, c in [(relu, 'ReLU', 'r'), (gelu, 'GELU', 'b'), (silu, 'SiLU', 'g')]:
    axes[0].plot(x, fn(x), color=c, label=name, linewidth=2)
axes[0].set_title('激活函数图像对比', fontproperties=chinese_font)
axes[0].legend()
axes[0].grid(True, alpha=0.3)

gelu_grad = lambda x: norm.cdf(x) + x * norm.pdf(x)
relu_grad = lambda x: (x > 0).astype(float)
axes[1].plot(x, relu_grad(x), 'r-', label='ReLU 梯度', linewidth=2)
axes[1].plot(x, gelu_grad(x), 'b-', label='GELU 梯度', linewidth=2)
axes[1].set_title('梯度对比（ReLU在x=0处不连续）', fontproperties=chinese_font)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
output_path = 'fig_07_09_01.png'
if os.path.exists(output_path):
    os.remove(output_path)
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"图表已保存至 {output_path}")
plt.show()