import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm


from _cnfont import setup_cn_font
setup_cn_font()
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(2026)
dim_size = 10
vector_len = dim_size * dim_size

pattern_X = np.eye(dim_size) + np.fliplr(np.eye(dim_size))
pattern_X = np.where(pattern_X > 0, 1.0, -1.0).ravel()

pattern_O = -np.ones((dim_size, dim_size))
pattern_O[0,:] = 1; pattern_O[-1,:] = 1; pattern_O[:,0] = 1; pattern_O[:,-1] = 1
pattern_O = pattern_O.ravel()

pattern_I = -np.ones((dim_size, dim_size))
pattern_I[:, dim_size//2] = 1.0; pattern_I[:, dim_size//2 - 1] = 1.0
pattern_I = pattern_I.ravel()

Memory_Bank = np.vstack([pattern_X, pattern_O, pattern_I])

def modern_hopfield_update(xi, mem_bank, beta=2.5):
    scores = beta * (mem_bank @ xi)
    weights = np.exp(scores - np.max(scores))
    weights /= np.sum(weights)
    return weights @ mem_bank

noisy_input = pattern_X.copy()
flip_indices = np.random.choice(vector_len, size=int(0.35 * vector_len), replace=False)
noisy_input[flip_indices] *=-1.0

step1_res = modern_hopfield_update(noisy_input, Memory_Bank, beta=3.0)
step2_res = modern_hopfield_update(step1_res, Memory_Bank, beta=3.0)

fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
axes[0].imshow(pattern_X.reshape(dim_size,dim_size), cmap='gray')
axes[0].set_title('1. 存入的原初核心记忆 X', fontsize=11)

axes[1].imshow(noisy_input.reshape(dim_size,dim_size), cmap='gray')
axes[1].set_title('2. 恶劣残缺 35% 噪声查询', fontsize=11)

axes[2].imshow(step1_res.reshape(dim_size,dim_size), cmap='gray')
axes[2].set_title('3. 霍普菲尔德能量吸引下沉 1 步', fontsize=11)

axes[3].imshow(np.sign(step2_res).reshape(dim_size,dim_size), cmap='gray')
axes[3].set_title('4. 极速吸入坑底：100% 绝对无损复原!', fontsize=11)

for ax in axes: ax.axis('off')
plt.suptitle('现代霍普菲尔德物理能量场实录：把残缺输入无损吸引拉回绝美记忆吸引子坑底', fontsize=13)
plt.tight_layout()
plt.savefig('fig_08_06_01.png', dpi=150)
plt.show()

print(f"图表已保存至 fig_08_06_01.png")