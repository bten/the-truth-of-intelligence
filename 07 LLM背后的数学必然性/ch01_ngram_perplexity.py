import numpy as np
from collections import defaultdict, Counter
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

def tokenize(text):
    return text.lower().split()

def build_bigram_model(corpus):
    unigram_counts = Counter()
    bigram_counts = defaultdict(Counter)
    
    for sentence in corpus:
        tokens = ['<BOS>'] + tokenize(sentence) + ['<EOS>']
        for i, token in enumerate(tokens):
            unigram_counts[token] += 1
            if i < len(tokens) - 1:
                bigram_counts[token][tokens[i+1]] += 1
    
    vocab = set(unigram_counts.keys())
    bigram_probs = {}
    
    for w1 in bigram_counts:
        total = sum(bigram_counts[w1].values()) + len(vocab)
        bigram_probs[w1] = {}
        for w2 in vocab:
            bigram_probs[w1][w2] = (bigram_counts[w1].get(w2, 0) + 1) / total
    
    return bigram_probs, vocab

def compute_perplexity(sentence, bigram_probs, vocab):
    tokens = ['<BOS>'] + tokenize(sentence) + ['<EOS>']
    log_prob_sum = 0.0
    n = len(tokens) - 1
    
    for i in range(len(tokens) - 1):
        w1, w2 = tokens[i], tokens[i+1]
        if w1 in bigram_probs and w2 in bigram_probs[w1]:
            prob = bigram_probs[w1][w2]
        else:
            prob = 1.0 / len(vocab)
        log_prob_sum += np.log(prob)
    
    perplexity = np.exp(-log_prob_sum / n)
    return perplexity

corpus = [
    "the cat sat on the mat",
    "the dog sat on the floor",
    "the cat and the dog are friends",
    "she sat on the chair and read a book",
    "he sat on the bench in the park",
    "the book is on the table",
    "a cat is a small animal",
]

bigram_probs, vocab = build_bigram_model(corpus)

test_sentences = [
    "the cat sat on the floor",
    "the dog read a book",
    "apple likes running mathematics",
]

print("句子困惑度对比：")
print("-" * 60)
for sent in test_sentences:
    ppl = compute_perplexity(sent, bigram_probs, vocab)
    print(f"PPL={ppl:8.2f} | {sent}")

vocab_size = 50000
n_values = [1, 2, 3, 4, 5]
param_counts = [vocab_size ** n for n in n_values]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.semilogy(n_values, param_counts, 'bo-', linewidth=2, markersize=8)
ax1.set_xlabel('n-gram 阶数 n', fontproperties=chinese_font)
ax1.set_ylabel('参数量（对数坐标）', fontproperties=chinese_font)
ax1.set_title(f'n-gram 参数量的组合爆炸（词表大小={vocab_size}）', fontproperties=chinese_font)
ax1.grid(True, alpha=0.3)
for n, p in zip(n_values, param_counts):
    ax1.annotate(f'{p:.2e}', (n, p), textcoords="offset points", xytext=(10, 5))

models = ['均匀分布\nPPL=V', '二元语法\nPPL≈1000', '三元语法\nPPL≈200', '神经网络LM\nPPL≈50', 'GPT-4\nPPL<10']
ppls = [50000, 1000, 200, 50, 8]
ax2.bar(models, ppls, color=['gray', 'orange', 'yellow', 'lightblue', 'green'], alpha=0.7)
ax2.set_ylabel('困惑度 PPL（越低越好）', fontproperties=chinese_font)
ax2.set_title('不同语言模型的困惑度演进（示意）', fontproperties=chinese_font)
ax2.set_yscale('log')
ax2.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
output_path = 'fig_07_01_01.png'
if os.path.exists(output_path):
    os.remove(output_path)
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"\n图表已保存至 {output_path}")
plt.show()