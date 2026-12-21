"""
NL2SQL：把开放文本生成压成对模式（schema）的条件分类 —— 数值验证
参考：苏剑林《基于Bert的NL2SQL模型：一个简明的Baseline》 https://spaces.ac.cn/archives/6771

给定问题 q 与表 T（n 列），baseline 把 SQL 分解成四个互相独立的头：
    p(y|q,T) = p(conn|q) Π_j p(sel_j,agg_j|q,c_j) Π_t p(tag_t|q) ...
SELECT/agg 头是每列 7 类（6 种聚合 + 不选），条件值是逐字 5 类标注，
条件列由“值向量 × 表头向量”的相似度 softmax 决定。关键数学事实：
模式链接把输出空间从“词表上的自由串”换成“列集合上的分类”，熵从
L log V 降到 n log 7；但四个头独立意味着精确匹配率是各头准确率的乘积。
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    rng = np.random.default_rng(2025)

    # [1] 输出空间与熵
    n, L, V = 10, 20, 100
    sel_space = 7 ** n
    text_space = V ** L
    struct_log10 = n * np.log10(7) + L * np.log10(5) + np.log10(3)
    ratio = (n * np.log(7)) / (L * np.log(V))
    print(f'[1] n=10,L=20,V=100：SELECT/agg 空间 7^10={sel_space:.6e}，'
          f'自由文本 100^20={text_space:.1e}；结构化整体 10^{struct_log10:.4f}；'
          f'熵比 n log7/(L logV)={ratio:.6f}')

    # [2] 四个头的精确匹配率 = 各头准确率之积
    p = np.array([0.95, 0.90, 0.85, 0.80])
    M = 200000
    ok = rng.random((M, 4)) < p
    em = ok.all(axis=1).mean()
    print(f'[2] p=0.95/0.90/0.85/0.80：精确匹配 MC={em:.6f}，'
          f'乘积={p.prod():.6f}；达到 0.58 需每头 {0.58 ** 0.25:.6f}，'
          f'5 头 {0.58 ** 0.2:.6f}')

    # [3] 多对一：不同的 SQL 可以返回同一结果
    R, C, N = 200, 5, 5000
    table = rng.integers(0, 3, size=(R, C))
    results = []
    for _ in range(N):
        c, d = rng.integers(0, C, size=2)
        op, val = rng.integers(0, 3, size=2)
        col = table[:, d]
        mask = (col > val) if op == 0 else ((col < val) if op == 1 else (col == val))
        results.append((int(c), int(mask.sum())))
    uniq = len(set(results))
    print(f'[3] {N} 条随机 SQL 只产生 {uniq} 个不同 (select,count) 结果，'
          f'平均重数 {N / uniq:.6f}')

    # [4] 条件值的逐字标注空间 vs 合法跨度
    tags = 5 ** L
    spans = L * (L + 1) // 2
    print(f'[4] 条件值：5^20={tags:.6e} 种逐字标签，合法单跨度只有 '
          f'{spans} 个，压缩比 {tags / spans:.6e}')

    # [5] 模式链接：自由生成列名 vs 在列集合上分类
    col_tokens, col_vocab, n_col = 3, 10000, 10
    h_free = col_tokens * np.log(col_vocab)
    h_link = np.log(n_col)
    print(f'[5] 模式链接：3 token×10k 词表的熵 {h_free:.6f} nats，'
          f'10 列分类的熵 {h_link:.6f} nats，比值 {h_link / h_free:.6f}')

    # 图
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    ax = axes[0, 0]
    labels = ['free text\n$V^L$', 'structured\nSQL', 'SELECT\n$7^n$',
              'span\n$L(L+1)/2$']
    vals = [np.log10(float(text_space)), struct_log10,
            np.log10(float(sel_space)), np.log10(float(spans))]
    ax.bar(labels, vals, color=['#e53e3e', '#2b6cb0', '#38a169', '#805ad5'])
    ax.set_ylabel('$\\log_{10}$(output space)')
    ax.set_title('(A) Schema linking compresses the output space', fontsize=10)
    ax.grid(alpha=0.3, axis='y')

    ax = axes[0, 1]
    pp = np.linspace(0.5, 1.0, 200)
    ax.plot(pp, pp ** 4, color='#2b6cb0', label='4 heads')
    ax.plot(pp, pp ** 5, color='#e53e3e', ls='--', label='5 heads')
    ax.axhline(0.58, color='k', lw=0.8, ls=':')
    ax.axvline(0.58 ** 0.25, color='k', lw=0.8, ls=':')
    ax.set_xlabel('per-head accuracy $p$'); ax.set_ylabel('exact match $p^h$')
    ax.set_title('(B) Exact match is a product, not an average', fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[1, 0]
    counts = {}
    for r in results:
        counts[r] = counts.get(r, 0) + 1
    mult = np.array(list(counts.values()))
    ax.hist(mult, bins=20, color='#38a169', alpha=0.85)
    ax.set_xlabel('multiplicity of a result pair')
    ax.set_ylabel('count')
    ax.set_title(f'(C) {N} SQLs → {uniq} results', fontsize=10)
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    ax.bar(['free column\nname', '1-of-$n$\nclassification'],
           [h_free, h_link], color=['#e53e3e', '#2b6cb0'], width=0.5)
    ax.set_ylabel('entropy (nats)')
    ax.set_title('(D) Schema linking replaces generation by classification',
                 fontsize=10)
    ax.grid(alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig('fig_07_01_nl2sql.png', dpi=150, bbox_inches='tight')
    print('图已保存：fig_07_01_nl2sql.png')


if __name__ == '__main__':
    main()
