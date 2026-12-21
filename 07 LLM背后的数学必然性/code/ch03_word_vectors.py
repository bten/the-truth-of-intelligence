import numpy as np
from sklearn.decomposition import PCA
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

def cosine_similarity(u, v):
    return np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))

np.random.seed(42)
dim = 50

def make_word_vectors():
    animal_base = np.random.randn(dim)
    pet_direction = np.random.randn(dim) * 0.5
    vehicle_base = np.random.randn(dim) * 0.8
    
    cat = animal_base + pet_direction + np.random.randn(dim) * 0.1
    dog = animal_base + pet_direction + np.random.randn(dim) * 0.1
    tiger = animal_base - pet_direction + np.random.randn(dim) * 0.1
    lion = animal_base - pet_direction + np.random.randn(dim) * 0.1
    
    car = vehicle_base + np.random.randn(dim) * 0.1
    bus = vehicle_base + np.random.randn(dim) * 0.1
    
    royalty = np.random.randn(dim)
    gender_dir = np.random.randn(dim) * 0.5
    king = royalty + gender_dir + np.random.randn(dim) * 0.05
    queen = royalty - gender_dir + np.random.randn(dim) * 0.05
    man = gender_dir + np.random.randn(dim) * 0.05
    woman = -gender_dir + np.random.randn(dim) * 0.05
    
    words = ['猫', '狗', '老虎', '狮子', '汽车', '公共汽车', '国王', '女王', '男人', '女人']
    vectors = np.array([cat, dog, tiger, lion, car, bus, king, queen, man, woman])
    
    return words, vectors

words, vectors = make_word_vectors()
word2vec = {w: v for w, v in zip(words, vectors)}

n = len(words)
sim_matrix = np.zeros((n, n))
for i in range(n):
    for j in range(n):
        sim_matrix[i][j] = cosine_similarity(vectors[i], vectors[j])

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

im = axes[0].imshow(sim_matrix, cmap='RdYlGn', vmin=-1, vmax=1)
axes[0].set_xticks(range(n))
axes[0].set_yticks(range(n))
axes[0].set_xticklabels(words, rotation=45)
axes[0].set_yticklabels(words)
axes[0].set_title('余弦相似度矩阵（绿色=相似，红色=不相似）', fontproperties=chinese_font)
plt.colorbar(im, ax=axes[0])

pca = PCA(n_components=2, random_state=42)
vectors_2d = pca.fit_transform(vectors)

colors = ['blue', 'blue', 'blue', 'blue', 'red', 'red', 'green', 'green', 'green', 'green']

for i, (word, color) in enumerate(zip(words, colors)):
    axes[1].scatter(vectors_2d[i, 0], vectors_2d[i, 1], c=color, s=100, zorder=5)
    axes[1].annotate(word, (vectors_2d[i, 0], vectors_2d[i, 1]), xytext=(5, 5), textcoords='offset points', fontsize=11)

axes[1].set_title('PCA 二维可视化（蓝=动物，红=交通工具，绿=人物）', fontproperties=chinese_font)
axes[1].grid(True, alpha=0.3)
axes[1].legend(['动物', '交通工具', '人物'], loc='upper right')

plt.tight_layout()
output_path = 'fig_07_03_01.png'
if os.path.exists(output_path):
    os.remove(output_path)
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"图表已保存至 {output_path}")
plt.show()

print("\n=== 词向量算术验证 ===")
result = word2vec['国王'] - word2vec['男人'] + word2vec['女人']

similarities = {}
for word, vec in word2vec.items():
    if word not in ['国王', '男人', '女人']:
        similarities[word] = cosine_similarity(result, vec)

sorted_sims = sorted(similarities.items(), key=lambda x: x[1], reverse=True)
print("国王 - 男人 + 女人 最相似的词：")
for word, sim in sorted_sims[:3]:
    print(f"  {word}: {sim:.4f}")

print(f"\n直接计算：cos(结果, '女王') = {cosine_similarity(result, word2vec['女王']):.4f}")