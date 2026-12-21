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

def scaling_law_loss(N, D, C=1.0, alpha=0.7, beta=0.3):
    return C * (N ** (-alpha) + D ** (-beta))

model_sizes = np.logspace(6, 12, 100)
data_sizes = np.logspace(9, 15, 100)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

for D in [10**10, 10**12, 10**14]:
    loss = scaling_law_loss(model_sizes, D)
    axes[0].loglog(model_sizes, loss, label=f'D={D:.0e}', linewidth=2)
axes[0].set_xlabel('模型参数 N', fontproperties=chinese_font)
axes[0].set_ylabel('损失（PPL/交叉熵）', fontproperties=chinese_font)
axes[0].set_title('损失随模型规模的缩放（固定数据量）', fontproperties=chinese_font)
axes[0].legend()
axes[0].grid(True, alpha=0.3)

for N in [10**8, 10**10, 10**12]:
    loss = scaling_law_loss(N, data_sizes)
    axes[1].loglog(data_sizes, loss, label=f'N={N:.0e}', linewidth=2)
axes[1].set_xlabel('训练数据量 D', fontproperties=chinese_font)
axes[1].set_ylabel('损失（PPL/交叉熵）', fontproperties=chinese_font)
axes[1].set_title('损失随数据量的缩放（固定模型规模）', fontproperties=chinese_font)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
output_path = 'fig_07_16_01.png'
if os.path.exists(output_path):
    os.remove(output_path)
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"图表已保存至 {output_path}")
plt.show()

print("\n=== Chinchilla 最优分配 ===")
alpha, beta = 0.7, 0.3
total_compute = [10**18, 10**20, 10**22]
for C in total_compute:
    optimal_ratio = (alpha / beta) ** (1 / (alpha + beta))
    N_opt = C ** (alpha / (alpha + beta)) / optimal_ratio
    D_opt = C ** (beta / (alpha + beta)) * optimal_ratio
    print(f"总计算量 C={C:.0e}: 最优参数 N≈{N_opt:.0e}, 最优数据 D≈{D_opt:.0e}")