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

def softmax(x, axis=-1):
    x_max = np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x - x_max)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)

def multihead_attention(X, W_Q, W_K, W_V, W_O, h):
    n, d_model = X.shape
    d_k = d_model // h
    
    Q = (X @ W_Q).reshape(n, h, d_k).transpose(1, 0, 2)
    K = (X @ W_K).reshape(n, h, d_k).transpose(1, 0, 2)
    V = (X @ W_V).reshape(n, h, d_k).transpose(1, 0, 2)
    
    scores = Q @ K.transpose(0, 2, 1) / np.sqrt(d_k)
    attn_weights = softmax(scores, axis=-1)
    output = attn_weights @ V
    
    output = output.transpose(1, 0, 2).reshape(n, d_model)
    output = output @ W_O
    
    return output, attn_weights

np.random.seed(42)
words = ["猫", "坐", "在", "垫子", "上", "。"]
n = len(words)
d_model = 24
h = 4
d_k = d_model // h

np.random.seed(0)
base_vectors = np.random.randn(d_model)
animal_vec = base_vectors + np.random.randn(d_model) * 0.3
verb_vec = base_vectors + np.random.randn(d_model) * 0.3 + np.array([1.0] * d_model)
prep_vec = base_vectors + np.random.randn(d_model) * 0.3 + np.array([-0.5] * d_model)
noun_vec = base_vectors + np.random.randn(d_model) * 0.3 + np.array([0.5] * d_model)
punct_vec = np.random.randn(d_model) * 0.5

X = np.array([
    animal_vec,  
    verb_vec,    
    prep_vec,    
    noun_vec,    
    prep_vec,    
    punct_vec    
])

W_Q = np.random.randn(d_model, d_model) * 0.5
W_K = np.random.randn(d_model, d_model) * 0.5
W_V = np.random.randn(d_model, d_model) * 0.1
W_O = np.random.randn(d_model, d_model) * 0.1

output, attn_weights = multihead_attention(X, W_Q, W_K, W_V, W_O, h)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

im = axes[0].imshow(attn_weights[0], cmap='Blues', vmin=0, vmax=1)
axes[0].set_xticks(range(n))
axes[0].set_yticks(range(n))
axes[0].set_xticklabels(words)
axes[0].set_yticklabels(words)
axes[0].set_title('头1注意力权重', fontproperties=chinese_font)
plt.colorbar(im, ax=axes[0])

avg_attn = np.mean(attn_weights, axis=0)
im2 = axes[1].imshow(avg_attn, cmap='Blues', vmin=0, vmax=1)
axes[1].set_xticks(range(n))
axes[1].set_yticks(range(n))
axes[1].set_xticklabels(words)
axes[1].set_yticklabels(words)
axes[1].set_title('所有头的平均注意力权重', fontproperties=chinese_font)
plt.colorbar(im2, ax=axes[1])

plt.tight_layout()
output_path = 'fig_07_07_01.png'
if os.path.exists(output_path):
    os.remove(output_path)
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"图表已保存至 {output_path}")
plt.show()

print("\n=== 多头注意力参数计算 ===")
total_params = 3 * d_model * d_model + d_model * d_model
single_head_params = 3 * d_model * d_model + d_model * d_model
print(f"多头注意力（h={h}, d_model={d_model}, d_k={d_k}）:")
print(f"  总参数: {total_params:,}")
print(f"  等效单头（d_model={d_model}）: {single_head_params:,}")
print(f"  每个头参数: {total_params // h:,}")