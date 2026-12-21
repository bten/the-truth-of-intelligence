import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm


from _cnfont import setup_cn_font
setup_cn_font()
plt.rcParams['axes.unicode_minus'] = False

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def ebbinghaus_decay(t, tau=30, boost_factor=2.0):
    return np.exp(-t / tau)

def vector_retrieval(query, memory_bank, memory_strengths=None, top_k=5):
    similarities = []
    for i, mem in enumerate(memory_bank):
        sim = cosine_similarity(query, mem)
        if memory_strengths is not None:
            sim *= memory_strengths[i]
        similarities.append((i, sim))
    similarities.sort(key=lambda x: x[1], reverse=True)
    return similarities[:top_k]

np.random.seed(42)
dim = 128
num_memories = 1000
num_relevant = 10

relevant_memories = np.random.randn(num_relevant, dim)
relevant_memories /= np.linalg.norm(relevant_memories, axis=1, keepdims=True)

noise_memories = np.random.randn(num_memories - num_relevant, dim)
noise_memories /= np.linalg.norm(noise_memories, axis=1, keepdims=True)

memory_bank = np.vstack([relevant_memories, noise_memories])

query = relevant_memories[0] + 0.1 * np.random.randn(dim)
query /= np.linalg.norm(query)

retrieved_without_filter = vector_retrieval(query, memory_bank, top_k=10)
relevant_count_raw = sum(1 for idx, _ in retrieved_without_filter if idx < num_relevant)
print(f"原始检索（无遗忘过滤）：")
print(f"  Top-10 检索中相关记忆数量: {relevant_count_raw}/{num_relevant}")
print()

days = np.arange(0, 100, 1)
memory_ages = np.random.rand(num_memories) * 90
memory_strengths = ebbinghaus_decay(memory_ages, tau=15)

for i in range(num_relevant):
    memory_strengths[i] = ebbinghaus_decay(5, tau=15)

retrieved_with_filter = vector_retrieval(query, memory_bank, memory_strengths, top_k=10)
relevant_count_filtered = sum(1 for idx, _ in retrieved_with_filter if idx < num_relevant)
print(f"应用艾宾浩斯遗忘过滤后：")
print(f"  Top-10 检索中相关记忆数量: {relevant_count_filtered}/{num_relevant}")
print()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(days, ebbinghaus_decay(days, tau=15), 'b-', label='半衰期 15 天')
ax1.plot(days, ebbinghaus_decay(days, tau=30), 'r-', label='半衰期 30 天')
ax1.plot(days, ebbinghaus_decay(days, tau=7), 'g-', label='半衰期 7 天')
ax1.axhline(y=0.1, color='k', linestyle='--', label='淘汰阈值')
ax1.set_xlabel('时间（天）')
ax1.set_ylabel('记忆强度')
ax1.set_title('艾宾浩斯遗忘曲线：指数衰减动力学')
ax1.legend()
ax1.grid(True, alpha=0.3)

raw_similarities = [sim for _, sim in vector_retrieval(query, memory_bank, top_k=20)]
filtered_similarities = [sim for _, sim in vector_retrieval(query, memory_bank, memory_strengths, top_k=20)]

ax2.plot(range(1, 21), raw_similarities, 'b-o', label='无遗忘过滤')
ax2.plot(range(1, 21), filtered_similarities, 'r-s', label='艾宾浩斯遗忘过滤')
ax2.set_xlabel('检索排名')
ax2.set_ylabel('相似度')
ax2.set_title('向量检索相似度对比：有无遗忘过滤')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig_08_05_01.png', dpi=150)
plt.show()

print(f"=== 向量检索与艾宾浩斯遗忘动力学验证 ===")
print(f"记忆库总容量: {num_memories}")
print(f"相关记忆数量: {num_relevant}")
print(f"无遗忘过滤 Top-10 召回率: {relevant_count_raw/num_relevant*100:.2f}%")
print(f"有遗忘过滤 Top-10 召回率: {relevant_count_filtered/num_relevant*100:.2f}%")
print()
print(f"图表已保存至 fig_08_05_01.png")