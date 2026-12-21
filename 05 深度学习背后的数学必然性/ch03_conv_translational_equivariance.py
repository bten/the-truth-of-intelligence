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
        win_font_paths = [
            'C:/Windows/Fonts/simhei.ttf',
            'C:/Windows/Fonts/msyh.ttc',
            'C:/Windows/Fonts/simsun.ttc',
            'C:/Windows/Fonts/msyhbd.ttc',
        ]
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

def conv2d_naive(image, kernel):
    img_h, img_w = image.shape
    k_h, k_w = kernel.shape
    pad_h, pad_w = k_h // 2, k_w // 2
    padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant')
    out = np.zeros_like(image)
    for i in range(img_h):
        for j in range(img_w):
            out[i, j] = np.sum(padded[i:i+k_h, j:j+k_w] * kernel)
    return out

def conv2d_fft(image, kernel):
    img_h, img_w = image.shape
    k_h, k_w = kernel.shape
    k_padded = np.zeros_like(image)
    pad_h, pad_w = k_h // 2, k_w // 2
    k_padded[:k_h, :k_w] = kernel
    k_padded = np.roll(k_padded, -pad_h, axis=0)
    k_padded = np.roll(k_padded, -pad_w, axis=1)
    
    F_img = np.fft.fft2(image)
    F_ker = np.fft.fft2(k_padded)
    return np.real(np.fft.ifft2(F_img * F_ker))

np.random.seed(2026)
img_size = 80
sample_img = np.zeros((img_size, img_size))
sample_img[20:60, 25:55] = 1.0

kernel_laplace = np.array([
    [0,  0, -1,  0,  0],
    [0, -1, -2, -1,  0],
    [-1,-2, 16, -2, -1],
    [0, -1, -2, -1,  0],
    [0,  0, -1,  0,  0]
], dtype=float)

out_naive = conv2d_naive(sample_img, kernel_laplace)
out_fft = conv2d_fft(sample_img, kernel_laplace)

print(f"=== 频域 FFT 与时空卷积代数等效验证 ===")
print(f"两套算法输出矩阵最大绝对误差 = {np.max(np.abs(out_naive - out_fft)):.1e} (机器精度内完美吻合!)")

shifted_img = np.roll(sample_img, 15, axis=1)
conv_then_shift = np.roll(out_naive, 15, axis=1)
shift_then_conv = conv2d_naive(shifted_img, kernel_laplace)
print(f"平移等变定理校验误差 || T(Conv) - Conv(T) || = {np.max(np.abs(conv_then_shift - shift_then_conv)):.1e}")

fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5))
axes[0].imshow(sample_img, cmap='gray')
axes[0].set_title('原始输入几何图像', fontsize=12, fontproperties=chinese_font)
axes[1].imshow(out_naive, cmap='viridis')
axes[1].set_title('滑动卷积提取边缘', fontsize=12, fontproperties=chinese_font)
axes[2].imshow(shift_then_conv, cmap='viridis')
axes[2].set_title('先平移后卷积响应特征严格跟着同向挪动', fontsize=12, fontproperties=chinese_font)
for ax in axes: ax.axis('off')
plt.tight_layout()
output_path = 'fig_05_03_01.png'
if os.path.exists(output_path):
    os.remove(output_path)
plt.savefig(output_path, dpi=150)
print(f"图片已保存: {output_path}")
plt.show()