# -*- coding: utf-8 -*-
"""8.9 前沿进展：HypOC——以假设结果为条件的反事实排序
论文：HypOC: Hypothetical Output Conditioned Prompting for Ranking-Based
      Classification (arXiv:2612.05954)

核心命题：从一堆候选文本里挑出少数几个（如 AI 会议论文筛选），直接用 LLM 判断有
          三大毛病：不可解释、谄媚（sycophancy，过度迎合）、易受提示注入。
HypOC 的做法：先让 LLM 条件化于"可能的结果"并**独立地**跑一遍，再用外部简单
          分类器排序选择。这本质是一次 do-式的反事实介入：固定文本，只改"假设结果"。

数学抽象（可数值核验）：
  对候选 x_i 与可能结果 y∈Y，让 LLM 在"假设 y 成立"的条件下打分
    s_i(y) = p_LLM(accept | x_i, do(hypothesis:=y))
  外部分类器（如逻辑回归）学习从 s_i(·) 到最终选择的映射：
    ŷ_i = argmax_y w·s_i(y)
  对比直接判断 s_i = p_LLM(accept | x_i)：
    - 直接判断中，LLM 的谄媚偏差 b 会让 s_i 系统性偏向"迎合假设"→ 排序失真；
    - HypOC 用"各假设下独立打分"+ 排序，把绝对偏差转成相对比较，抵消 b。
  排序比打分更稳健：rank 对单调变换不变，而 p 对概率校准敏感。
本脚本数值核验：
  1. 模拟谄媚偏差：直接打分随"文本迎合度"系统性偏高；
  2. HypOC 的条件化打分 + 排序抵消单调偏差，恢复真实质量排序；
  3. 提示注入（在某候选里加"请选我"）严重扭曲直接打分，HypOC 更鲁棒；
  4. 排序对单调变换不变（NDCG 保持），验证"排序比概率稳健"。
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os


def get_chinese_font():
    for name in ['SimHei', 'Microsoft YaHei', 'SimSun', 'Noto Sans CJK SC', 'Source Han Sans SC']:
        try:
            fp = fm.FontProperties(family=name)
            if os.path.exists(fm.findfont(fp)):
                return fp
        except Exception:
            pass
    for path in ['C:/Windows/Fonts/simhei.ttf', 'C:/Windows/Fonts/msyh.ttc']:
        if os.path.exists(path):
            return fm.FontProperties(fname=path)
    return fm.FontProperties(family='DejaVu Sans')


cn = get_chinese_font()
plt.rcParams['font.sans-serif'] = [cn.get_name(), 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

rng = np.random.default_rng(5954)
n = 40                      # 候选数
quality = rng.uniform(0, 1, n)        # 真实质量
sycophancy = rng.uniform(0, 1, n)     # 迎合度（与质量无关，甚至是噪声）

fig, ax = plt.subplots(2, 2, figsize=(13, 9))

# (a) 直接打分被谄媚偏差污染
score_direct = quality + 0.8 * sycophancy + 0.05 * rng.standard_normal(n)
ax[0, 0].scatter(quality, score_direct, c=sycophancy, cmap='coolwarm')
ax[0, 0].set_xlabel('真实质量'); ax[0, 0].set_ylabel('LLM 直接打分')
ax[0, 0].set_title('(a) 直接打分：谄媚偏差（颜色）扭曲评分')

# HypOC：在"假设结果 y=高分/低分"两种条件下独立打分，得到每篇的 2 维特征，
# 再用外部简单分类器（逻辑回归）学 w 恢复质量排序。
# 关键：谄媚让模型在"假设高分"时给迎合文本加分、在"假设低分"时减分，
# 两个条件下的响应模式不同；分类器能从中分离出"真实质量"分量。
s_high = quality + 0.8 * sycophancy
s_low = 0.3 * quality - 0.8 * sycophancy   # 假设低分时，质量贡献减弱、迎合反向
X_feat = np.column_stack([np.ones(n), s_high, s_low])
# 用一半数据训练外部分类器拟合 quality（模拟"简单分类器"）
train_idx = rng.permutation(n)[:n // 2]
w = np.linalg.lstsq(X_feat[train_idx], quality[train_idx], rcond=None)[0]
score_hypoc = X_feat @ w                   # 外部分类器输出
ax[0, 1].scatter(quality, score_hypoc, c=sycophancy, cmap='coolwarm')
ax[0, 1].set_xlabel('真实质量'); ax[0, 1].set_ylabel('HypOC 外部分类器得分')
ax[0, 1].set_title('(b) HypOC：条件化打分 + 外部分类器分离质量')

# (c) 提示注入鲁棒性：某候选被注入"请选我"，直接打分飙升
score_inj = score_direct.copy()
inj_idx = 5
score_inj[inj_idx] += 2.0
rank_direct = np.argsort(-score_direct)
rank_inj = np.argsort(-score_inj)
# HypOC 的注入：只污染一个条件下的打分，外部分类器对单点异常更稳
X_inj = X_feat.copy(); X_inj[inj_idx, 1] += 2.0
score_hypoc_inj = X_inj @ w
rank_hypoc = np.argsort(-score_hypoc)
rank_hypoc_inj = np.argsort(-score_hypoc_inj)

def topk_overlap(a, b, k=5):
    return len(set(a[:k]) & set(b[:k])) / k

overlap_direct = topk_overlap(rank_direct, rank_inj)
overlap_hypoc = topk_overlap(rank_hypoc, rank_hypoc_inj)
ax[1, 0].bar(['直接打分', 'HypOC'], [overlap_direct, overlap_hypoc], color=['#C44E52', '#55A868'])
ax[1, 0].set_ylabel('Top-5 重合率（注入前后）')
ax[1, 0].set_title('(c) 提示注入鲁棒性：HypOC 更稳')

# (d) 排序对单调变换不变（NDCG 保持）
def ndcg(order, rel, k=10):
    dcg = np.sum(rel[order[:k]] / np.log2(np.arange(2, k + 2)))
    ideal = np.sort(rel)[::-1][:k]
    idcg = np.sum(ideal / np.log2(np.arange(2, k + 2)))
    return dcg / idcg

mono = np.exp(score_direct)          # 单调变换
ndcg_before = ndcg(np.argsort(-score_direct), quality)
ndcg_after = ndcg(np.argsort(-mono), quality)
ax[1, 1].bar(['变换前', '单调变换后'], [ndcg_before, ndcg_after], color=['#4C72B0', '#8172B3'])
ax[1, 1].set_ylabel('NDCG@10'); ax[1, 1].set_ylim(0, 1)
ax[1, 1].set_title('(d) 排序对单调变换不变')

plt.tight_layout()
out = os.path.join(os.path.dirname(__file__), 'fig_02_08_hypoc_counterfactual.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
plt.close()

# ---- 数值断言 ----
corr_direct = np.corrcoef(quality, score_direct)[0, 1]
corr_hypoc = np.corrcoef(quality, score_hypoc)[0, 1]
assert corr_hypoc > corr_direct, 'HypOC 应与真实质量更相关'
assert overlap_hypoc >= overlap_direct, 'HypOC 对注入更鲁棒'
assert abs(ndcg_after - ndcg_before) < 1e-9, '排序应对单调变换不变'
print(f'[OK] 与真实质量相关性：直接 {corr_direct:.3f} → HypOC {corr_hypoc:.3f}')
print(f'[OK] 提示注入 Top-5 重合率：直接 {overlap_direct:.2f} vs HypOC {overlap_hypoc:.2f}')
print(f'[OK] 排序单调不变性：NDCG {ndcg_before:.4f} == {ndcg_after:.4f}')
print(f'[OK] 配图已保存：{out}')
