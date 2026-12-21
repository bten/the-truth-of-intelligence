# -*- coding: utf-8 -*-
"""
第7章 前沿进展配套代码：文本情感分类——从传统模型到深度学习
复现科学空间《文本情感分类（一）：传统模型》《（二）：深度学习模型》
(archives/3360, 3414) 的核心对照：
  传统模型 = 情感词典线性打分（词→±1 权值求和），性能受限于线性；
  引入非线性与词向量（此处用可学习的逻辑回归 + 词袋 n-gram 近似）后准确率提升。
在合成中文评论语料上验证：词典模型约 80% 量级，学习模型显著更高；
并展示"领域词"（耐摔/防水）需动态扩充词典才能命中。
"""
import os
import re
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
np.random.seed(3360)
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

pos_words = ['好', '喜欢', '满意', '快', '漂亮', '耐摔', '防水', '好用', '推荐']
neg_words = ['差', '失望', '慢', '难看', '卡', '坏', '糟糕', '退货', '坑']

def make_text(label, n):
    out = []
    for _ in range(n):
        if label == 1:
            core = np.random.choice(pos_words, size=np.random.randint(2, 5))
            noise = np.random.choice(neg_words, size=1) if np.random.rand() < 0.15 else []
        else:
            core = np.random.choice(neg_words, size=np.random.randint(2, 5))
            noise = np.random.choice(pos_words, size=1) if np.random.rand() < 0.15 else []
        toks = list(core)+list(noise)
        np.random.shuffle(toks)
        out.append("".join(toks))
    return out

texts = make_text(1, 500) + make_text(0, 500)
labels = np.array([1]*500 + [0]*500)

# 模型1：情感词典线性打分
domain_words = {'耐摔', '防水'}                          # 领域词，旧词典故意不含
pos_set, neg_set = set(pos_words)-domain_words, set(neg_words)
def dict_score(t):
    return sum(1 for w in pos_set if w in t) - sum(1 for w in neg_set if w in t)
pred_dict = np.array([1 if dict_score(t) > 0 else 0 for t in texts])
acc_dict = (pred_dict == labels).mean()

# 模型2：可学习模型（词袋 n-gram + 逻辑回归，非线性决策来自学习到的权值）
vec = CountVectorizer(analyzer='char', ngram_range=(1, 2))
X = vec.fit_transform(texts)
Xtr, Xte, ytr, yte = train_test_split(X, labels, test_size=0.3, random_state=3360)
clf = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
acc_learn = (clf.predict(Xte) == yte).mean()

# 模型3：给词典补上领域词后的提升
pos_set2 = set(pos_words)
pred_dict2 = np.array([1 if (sum(1 for w in pos_set2 if w in t)-sum(1 for w in neg_set if w in t)) > 0 else 0 for t in texts])
acc_dict2 = (pred_dict2 == labels).mean()

print("=" * 60)
print("情感分类准确率对照：")
print("  情感词典线性打分（缺领域词）  = %.4f" % acc_dict)
print("  情感词典 + 领域词扩充         = %.4f" % acc_dict2)
print("  可学习模型（词袋+逻辑回归）   = %.4f" % acc_learn)
print("=" * 60)
def score_with(wordset, t):
    return sum(1 for w in wordset if w in t) - sum(1 for w in neg_set if w in t)
test_word = '耐摔防水'   # 纯领域词，不含通用褒义词
print("领域词测试 '%s'：旧词典打分=%d, 补词后打分=%d" % (
    test_word, score_with(pos_set, test_word), score_with(pos_set2, test_word)))

fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
names = ['词典\n(缺领域词)', '词典\n(+领域词)', '学习模型']
accs = [acc_dict, acc_dict2, acc_learn]
axes[0].bar(names, accs, color=['tab:gray', 'tab:orange', 'tab:blue'])
axes[0].axhline(0.8, color='r', ls='--', label='生产可用线 0.8')
axes[0].set_ylim(0.5, 1.0); axes[0].legend(); axes[0].set_ylabel('准确率'); axes[0].set_title('三种模型准确率')
# 词典打分分布
scores = np.array([dict_score(t) for t in texts])
axes[1].hist(scores[labels==1], bins=20, alpha=.6, label='正类', color='tab:red')
axes[1].hist(scores[labels==0], bins=20, alpha=.6, label='负类', color='tab:green')
axes[1].legend(); axes[1].set_xlabel('词典线性打分'); axes[1].set_title('线性打分的重叠区→需要非线性')
plt.tight_layout()
out = os.path.join(BASE_DIR, 'fig_05_07_sentiment_models.png')
plt.savefig(out, dpi=130); plt.close()
print("图已保存:", out)
