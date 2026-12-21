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

def linear_warmup(step, warmup_steps, lr_max):
    if step < warmup_steps:
        return lr_max * step / warmup_steps
    return lr_max

def cosine_annealing(step, total_steps, lr_max):
    return lr_max * (1 + np.cos(np.pi * step / total_steps)) / 2

def linear_warmup_cosine_decay(step, warmup_steps, total_steps, lr_max):
    if step < warmup_steps:
        return lr_max * step / warmup_steps
    return lr_max * (1 + np.cos(np.pi * (step - warmup_steps) / (total_steps - warmup_steps))) / 2

total_steps = 10000
warmup_steps = 1000
lr_max = 1e-4

steps = np.arange(total_steps)
lr_linear = [linear_warmup(s, warmup_steps, lr_max) for s in steps]
lr_cosine = [cosine_annealing(s, total_steps, lr_max) for s in steps]
lr_warmup_cosine = [linear_warmup_cosine_decay(s, warmup_steps, total_steps, lr_max) for s in steps]

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(steps, lr_linear, 'r-', label='线性 Warmup', linewidth=2)
axes[0].plot(steps, lr_cosine, 'g-', label='余弦衰减', linewidth=2)
axes[0].plot(steps, lr_warmup_cosine, 'b-', label='Warmup + Cosine', linewidth=2)
axes[0].axvline(x=warmup_steps, color='orange', linestyle='--', label='Warmup结束')
axes[0].set_xlabel('训练步数', fontproperties=chinese_font)
axes[0].set_ylabel('学习率', fontproperties=chinese_font)
axes[0].set_title('学习率调度策略对比', fontproperties=chinese_font)
axes[0].legend()
axes[0].grid(True, alpha=0.3)

warmup_steps_options = [500, 1000, 2000]
for ws in warmup_steps_options:
    lr = [linear_warmup_cosine_decay(s, ws, total_steps, lr_max) for s in steps]
    axes[1].plot(steps, lr, label=f'Warmup={ws}步', linewidth=2)
axes[1].set_xlabel('训练步数', fontproperties=chinese_font)
axes[1].set_ylabel('学习率', fontproperties=chinese_font)
axes[1].set_title('不同 Warmup 长度的影响', fontproperties=chinese_font)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
output_path = 'fig_07_14_01.png'
if os.path.exists(output_path):
    os.remove(output_path)
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"图表已保存至 {output_path}")
plt.show()