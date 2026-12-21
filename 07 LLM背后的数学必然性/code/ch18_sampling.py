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

def softmax_stable(z, T=1.0):
    z = np.array(z) / T
    z -= np.max(z)
    exp_z = np.exp(z)
    return exp_z / exp_z.sum()

def temperature_sample(logits, T=1.0):
    p = softmax_stable(logits, T)
    return np.random.choice(len(p), p=p)

def top_p_sample(logits, p=0.9, T=1.0):
    probs = softmax_stable(logits, T)
    sorted_idx = np.argsort(probs)[::-1]
    sorted_probs = probs[sorted_idx]
    cumsum = np.cumsum(sorted_probs)
    cutoff = np.searchsorted(cumsum, p) + 1
    nucleus_idx = sorted_idx[:cutoff]
    nucleus_probs = sorted_probs[:cutoff]
    nucleus_probs /= nucleus_probs.sum()
    return np.random.choice(nucleus_idx, p=nucleus_probs)

logits = [2.0, 1.5, 0.5, 0.1]
print("不同温度下的 Softmax 分布：")
for T in [0.1, 0.5, 1.0, 2.0]:
    p = softmax_stable(logits, T)
    entropy = -np.sum(p * np.log(p + 1e-10))
    print(f"  T={T:.1f}: 分布={[f'{x:.3f}' for x in p]}, 熵={entropy:.3f}")

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

x = np.arange(len(logits))
temperatures = [0.1, 0.5, 1.0, 2.0]
width = 0.18
for idx, T in enumerate(temperatures):
    p = softmax_stable(logits, T)
    offset = (idx - 1.5) * width
    axes[0].bar(x + offset, p, width, label=f'T={T}', alpha=0.7)
axes[0].set_xticks(x)
axes[0].set_xticklabels(['词1\n(logit=2.0)', '词2\n(logit=1.5)', '词3\n(logit=0.5)', '词4\n(logit=0.1)'])
axes[0].set_title('温度参数对分布的影响', fontproperties=chinese_font)
axes[0].set_ylabel('概率', fontproperties=chinese_font)
axes[0].legend()
axes[0].grid(True, alpha=0.3, axis='y')

T_range = np.logspace(-1, 2, 100)
entropies = []
for T in T_range:
    p = softmax_stable(logits, T)
    H = -np.sum(p * np.log(p + 1e-15))
    entropies.append(H)

axes[1].semilogx(T_range, entropies, 'b-', linewidth=2)
axes[1].axvline(x=1.0, color='red', linestyle='--', label='T=1')
axes[1].axhline(y=np.log(len(logits)), color='green', linestyle='--', label=f'均匀分布熵={np.log(len(logits)):.2f}')
axes[1].set_xlabel('温度 T（对数坐标）', fontproperties=chinese_font)
axes[1].set_ylabel('分布熵 H', fontproperties=chinese_font)
axes[1].set_title('温度单调控制分布熵', fontproperties=chinese_font)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

p_values = [0.5, 0.7, 0.9, 0.99]
for p in p_values:
    probs = softmax_stable(logits, T=1.0)
    sorted_idx = np.argsort(probs)[::-1]
    sorted_probs = probs[sorted_idx]
    cumsum = np.cumsum(sorted_probs)
    cutoff = np.searchsorted(cumsum, p) + 1
    nucleus_size = cutoff
    axes[2].bar(p, nucleus_size, width=0.15, label=f'p={p}', alpha=0.7)
axes[2].set_xlabel('Top-p 阈值', fontproperties=chinese_font)
axes[2].set_ylabel('候选词数量', fontproperties=chinese_font)
axes[2].set_title('Top-p 采样的词汇截断效果', fontproperties=chinese_font)
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
output_path = 'fig_07_18_01.png'
if os.path.exists(output_path):
    os.remove(output_path)
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"\n图表已保存至 {output_path}")
plt.show()