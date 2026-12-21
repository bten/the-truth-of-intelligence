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

def lora_forward(X, W, A, B, alpha=1.0):
    d_in, d_out = W.shape
    rank = A.shape[1]
    return X @ W + alpha * (X @ A @ B) / rank

np.random.seed(42)
d_in, d_out = 512, 512
rank_options = [4, 8, 16, 32, 64]

full_params = d_in * d_out
lora_params = [(2 * d_in * r + 2 * d_out * r) for r in rank_options]
ratio = [lp / full_params * 100 for lp in lora_params]

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].bar(range(len(rank_options)), ratio, color=['red', 'orange', 'yellow', 'green', 'blue'], alpha=0.7)
axes[0].set_xticks(range(len(rank_options)))
axes[0].set_xticklabels([f'r={r}' for r in rank_options])
axes[0].set_ylabel('参数占比 (%)', fontproperties=chinese_font)
axes[0].set_xlabel('LoRA 秩 r', fontproperties=chinese_font)
axes[0].set_title('LoRA 参数效率（原始参数: {}）'.format(full_params), fontproperties=chinese_font)
axes[0].grid(True, alpha=0.3, axis='y')

for i, r in enumerate(rank_options):
    axes[0].text(i, ratio[i] + 1, f'{ratio[i]:.2f}%', ha='center', fontsize=9)

X = np.random.randn(100, d_in) * 0.5
W = np.random.randn(d_in, d_out) * 0.1

errors = []
for r in rank_options:
    A = np.random.randn(d_in, r) * 0.01
    B = np.random.randn(r, d_out) * 0.01
    y_full = X @ W
    y_lora = lora_forward(X, W, A, B)
    error = np.mean((y_full - y_lora) ** 2)
    errors.append(error)

axes[1].plot(rank_options, errors, 'b-', linewidth=2, markersize=8)
axes[1].set_xlabel('LoRA 秩 r', fontproperties=chinese_font)
axes[1].set_ylabel('重建误差', fontproperties=chinese_font)
axes[1].set_title('LoRA 秩对近似精度的影响', fontproperties=chinese_font)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
output_path = 'fig_07_20_01.png'
if os.path.exists(output_path):
    os.remove(output_path)
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"图表已保存至 {output_path}")
plt.show()