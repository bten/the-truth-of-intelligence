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

def attention(Q, K, V, mask=None):
    d = Q.shape[-1]
    scores = Q @ K.T
    scores = scores / np.sqrt(d)
    
    if mask is not None:
        scores = scores + mask * (-1e9)
    
    attn_weights = softmax(scores, axis=-1)
    output = attn_weights @ V
    
    return output, attn_weights

np.random.seed(42)
words = ["猫", "坐", "在", "垫子", "上", "。"]
n = len(words)
d = 8

d_model = 8
W_Q = np.random.randn(d_model, d) * 0.1
W_K = np.random.randn(d_model, d) * 0.1
W_V = np.random.randn(d_model, d) * 0.1

X = np.random.randn(n, d_model) * 0.5
Q = X @ W_Q
K = X @ W_K
V = X @ W_V

output, attn_weights = attention(Q, K, V)

causal_mask = np.triu(np.ones((n, n)), k=1)
output_causal, attn_weights_causal = attention(Q, K, V, mask=causal_mask)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

im1 = axes[0].imshow(attn_weights, cmap='Blues', vmin=0, vmax=1)
axes[0].set_xticks(range(n))
axes[0].set_yticks(range(n))
axes[0].set_xticklabels(words)
axes[0].set_yticklabels(words)
axes[0].set_title('双向注意力权重（行为Query，列为Key）', fontproperties=chinese_font)
plt.colorbar(im1, ax=axes[0])
for i in range(n):
    for j in range(n):
        axes[0].text(j, i, f'{attn_weights[i,j]:.2f}', ha='center', va='center', fontsize=7)

im2 = axes[1].imshow(attn_weights_causal, cmap='Blues', vmin=0, vmax=1)
axes[1].set_xticks(range(n))
axes[1].set_yticks(range(n))
axes[1].set_xticklabels(words)
axes[1].set_yticklabels(words)
axes[1].set_title('因果注意力权重（未来词被掩码）', fontproperties=chinese_font)
plt.colorbar(im2, ax=axes[1])

d_values = [8, 64, 512]
for d_val in d_values:
    n_samples = 10000
    u = np.random.randn(n_samples, d_val)
    v = np.random.randn(n_samples, d_val)
    dot_products = np.sum(u * v, axis=1)
    axes[2].hist(dot_products / np.sqrt(d_val), bins=50, alpha=0.5, density=True, label=f'd={d_val}（缩放后）')

axes[2].set_xlabel('点积值（缩放后）', fontproperties=chinese_font)
axes[2].set_ylabel('概率密度', fontproperties=chinese_font)
axes[2].set_title('缩放因子 1/√d 的效果（不同维度下，缩放后分布收敛）', fontproperties=chinese_font)
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
output_path = 'fig_07_05_01.png'
if os.path.exists(output_path):
    os.remove(output_path)
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"图表已保存至 {output_path}")
plt.show()

print("\n=== 缩放因子对 Softmax 的影响 ===")
for d_val in [8, 64, 512]:
    u = np.random.randn(d_val)
    v_list = [np.random.randn(d_val) for _ in range(10)]
    
    scores_raw = [np.dot(u, v) for v in v_list]
    softmax_raw = softmax(np.array(scores_raw))
    
    scores_scaled = [np.dot(u, v) / np.sqrt(d_val) for v in v_list]
    softmax_scaled = softmax(np.array(scores_scaled))
    
    print(f"\nd={d_val}:")
    print(f"  无缩放：max权重={max(softmax_raw):.4f}, 熵={-sum(p*np.log(p+1e-10) for p in softmax_raw):.4f}")
    print(f"  有缩放：max权重={max(softmax_scaled):.4f}, 熵={-sum(p*np.log(p+1e-10) for p in softmax_scaled):.4f}")