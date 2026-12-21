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

def relu(x):
    return np.maximum(0, x)

np.random.seed(42)

n_layers = 50
d_model = 64
x0 = np.random.randn(d_model)

gradients_no_residual = []
gradients_residual = []

for L in range(1, n_layers+1):
    x = x0.copy()
    grad = np.ones_like(x)
    
    for i in range(L):
        W = np.random.randn(d_model, d_model) * 0.1
        x = relu(W @ x)
        grad = W.T @ grad * (x > 0)
    
    gradients_no_residual.append(np.mean(np.abs(grad)))

for L in range(1, n_layers+1):
    x = x0.copy()
    grad = np.ones_like(x)
    
    for i in range(L):
        W = np.random.randn(d_model, d_model) * 0.1
        x = x + relu(W @ x)
        grad = grad + W.T @ grad * ((x - np.roll(x, 1)) > 0)
    
    gradients_residual.append(np.mean(np.abs(grad)))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(range(1, n_layers+1), gradients_no_residual, 'r-', label='无残差连接', linewidth=2)
axes[0].plot(range(1, n_layers+1), gradients_residual, 'b-', label='有残差连接', linewidth=2)
axes[0].set_xlabel('层数 L', fontproperties=chinese_font)
axes[0].set_ylabel('梯度范数（对数坐标）', fontproperties=chinese_font)
axes[0].set_yscale('log')
axes[0].set_title('残差连接对梯度消失的缓解', fontproperties=chinese_font)
axes[0].legend()
axes[0].grid(True, alpha=0.3)

theoretical_bound = [2**(-L/2) for L in range(1, n_layers+1)]
axes[1].plot(range(1, n_layers+1), gradients_no_residual, 'r-', label='实际梯度', linewidth=2)
axes[1].plot(range(1, n_layers+1), theoretical_bound, 'g--', label='理论下界 O(2^{-L/2})', linewidth=2)
axes[1].set_xlabel('层数 L', fontproperties=chinese_font)
axes[1].set_ylabel('梯度范数（对数坐标）', fontproperties=chinese_font)
axes[1].set_yscale('log')
axes[1].set_title('梯度消失的理论下界', fontproperties=chinese_font)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
output_path = 'fig_07_11_01.png'
if os.path.exists(output_path):
    os.remove(output_path)
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"图表已保存至 {output_path}")
plt.show()