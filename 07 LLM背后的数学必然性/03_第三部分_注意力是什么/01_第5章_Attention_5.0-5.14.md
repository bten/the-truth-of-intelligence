# 第三部分：注意力是什么？
---

## 第5章　Attention：一次可微分的检索
### 5.0 历史溯源与演进

**从神经注意力到Transformer革命**

注意力机制的思想最早源于人类视觉系统的选择性注意力（1980年代认知科学），后被引入神经网络（1990年代）。2017年Transformer的提出将注意力机制推向巅峰，使其成为现代AI的核心组件。

**关键事件演进**

| 时间 | 人物/应用 | 事件/模型 | 领域/关系 |
|------|-----------|-----------|-----------|
| 1980 | Treisman & Gelade | 视觉选择性注意的特征整合理论 | 认知科学 → 注意力 |
| 1986 | Rumelhart et al. | 连接主义中的注意力机制探索 | 神经网络 → 早期模型 |
| 1990 | Hochreiter & Schmidhuber | LSTM中的门控机制 | RNN → 记忆控制 |
| 2001 | Frank et al. | 神经机器翻译中的注意力雏形 | NLP → 序列建模 |
| 2014 | Bahdanau et al. | 神经机器翻译中的注意力机制 | NLP → 端到端翻译 |
| 2015 | Luong et al. | 注意力机制的统一框架 | NLP → 理论整理 |
| 2017 | Vaswani et al. | Transformer架构，自注意力机制 | 架构革命 → 并行计算 |
| 2018 | OpenAI | GPT-1，首次展示纯Transformer效果 | 预训练 → 少样本学习 |
| 2019 | Devlin et al. | BERT，双向Transformer | 预训练 → 微调范式 |
| 2021 | Brown et al. | GPT-3，千亿参数的注意力扩展 | 规模效应 → 涌现能力 |
| 2023 | Dao et al. | Flash Attention，IO优化 | 工程 → 效率提升 |
| 2024 | Mamba | 基于状态空间模型的注意力替代 | 架构创新 → 线性复杂度 |

### 5.1 问题与挑战
循环神经网络（RNN）处理序列的方式像一个阅读者从左到右逐字阅读，只保留一个固定大小的"记忆向量"。这个方式有一个根本缺陷：随着序列变长，早期词的信息必然逐渐被后续词的信息覆盖，产生**记忆消退**（memory decay）问题。

对于句子"这本书，我花了三年才找到，终于读完了，它让我_____"，最后一个空格要填什么，取决于整本书的内容，而不仅仅是最近几个词。RNN在处理这种长距离依赖时几乎必然失败。

**核心挑战**：设计一种机制，能让模型在预测当前词时，**直接访问**序列中任意位置的词，不受距离限制。同时，这种机制必须是可微分的（支持端到端训练），且计算高效。

### 5.2 共识与争议
**共识：QKV解耦的注意力机制是解决长距离依赖的有效方案**

自Vaswani等人2017年发表《Attention Is All You Need》以来，基于Query-Key-Value的注意力机制已成为NLP乃至整个深度学习领域的标准组件。其有效性在无数任务和模型上得到验证。

**争议①：缩放因子 **$`1/\sqrt{d}`$** 是数学必然还是经验trick？**

我们将在本章严格证明：缩放因子来自高维内积方差随维度线性增长的数学事实。这是数学推导的结论，不是"看起来有效"的启发式方法。但争议在于：是否存在其他归一化方式也能达到相同效果？

**争议②：注意力权重能解释模型行为吗？**

"注意力即解释性"的观点广泛流传，但2019年以来的多篇论文（Jain & Wallace, 2019; Wiegreffe & Pinter, 2019）证明：注意力权重与输出特征贡献之间存在显著不一致，高注意力权重不等于高重要性。注意力机制是计算工具，不是因果解释。

**争议③："软检索"类比是否过度简化？**

图书馆查书的类比确实有助于建立直觉，但Attention的数学本质是一个**可微分的加权平均**，不是离散的检索。这个类比的边界在于：图书馆查书返回一本书，而Attention返回所有书的加权混合。

### 5.3 直觉
**图书馆类比**

你走进一个图书馆（Key-Value存储），带着一个问题（Query）：

+ Query：你的问题（例如"法国的首都是哪里？"）
+ Key：每本书的标题/摘要（用于匹配）
+ Value：每本书的内容（实际信息）

查找过程：

1. 计算你的Query与每本书Key的相似度（匹配度）
2. 相似度高的书赋予高权重，相似度低的书赋予低权重
3. 按权重组合所有书的Value（加权平均），得到答案

**"软检索"的关键**

传统的检索系统（例如SQL查询）是**硬检索**：完全匹配则返回，不匹配则丢弃，返回结果是离散的。

Attention是**软检索**：每本书都有一个连续的权重（通过Softmax保证权重之和为1），返回结果是所有Value的连续加权组合。这种软化使得整个过程可微分——可以通过梯度下降端到端训练。

### 5.4 数学
#### 定理 5.1　双线性评分的矩阵表示

设 $`q,k\in\mathbb R^d`$。固定一方后，若评分对另一方保持加法与数乘，且交换双方后也成立，就称评分为双线性。例如 $`s(au+bv,k)=a s(u,k)+b s(v,k)`$。

取标准基 $`e_i`$，令 $`M_{ij}=s(e_i,e_j)`$。依次展开两个向量，有
```math
s(q,k)=\sum_{i,j}q_i k_j s(e_i,e_j)=q^\top M k.
```
每个双线性评分都唯一确定其矩阵 $`M`$。反过来，任意固定实矩阵 $`M`$ 都给出可微的双线性评分。把查询和键按行排列，全部分数可以一次算出，$`S=QMK^\top`$。

为什么常用点积？取 $`M=I`$ 就得到 $`QK^\top`$。取 $`M=\mathrm{diag}(2,1)`$ 则会让第一维贡献加倍，两者都满足上述要求。若 $`Q=XW_Q`$ 且查询投影可自由学习，在投影与评分之间没有其他约束或变换时，还能把 $`W_QM`$ 合并为一个新投影。这样，评分阶段只需一次普通矩阵乘法。

> **结论的边界**：双线性评分 $`q^\top W k`$ 的矩阵表示成立于**固定查询/键的向量空间与给定参数化矩阵**下；它刻画的是"双线性形式"这一类评分，不是"注意力的唯一形式"。加性评分（Bahdanau）、MLP 评分、相对位置偏置与核化/线性注意力不在同一参数化类中，无法由该表示推出。所谓"唯一性对象"应明确为：给定双线性类与维度 $`d_k`$ 时矩阵 $`W`$ 的表示，而非注意力机制本身的唯一性。

#### 定理5.2：缩放因子 $`1/\sqrt{d}`$ 的方差分析
**问题设定**

计算 $`\mathbf{q} \cdot \mathbf{k}`$ 后，需要通过 Softmax 将相似度分数归一化为概率权重。问题是：随着维度 $`d`$ 增大，点积的数值会如何变化？

**推导**

设 $`\mathbf{q} = (q_1, \ldots, q_d)`$ 和 $`\mathbf{k} = (k_1, \ldots, k_d)`$，其中各分量独立同分布于 $`\mathcal{N}(0, \sigma^2)`$。

点积 $`\mathbf{q} \cdot \mathbf{k} = \sum_{i=1}^d q_i k_i`$

各 $`q_i k_i`$ 的期望和方差：

$`\mathbb{E}[q_i k_i] = \mathbb{E}[q_i] \cdot \mathbb{E}[k_i] = 0`$

$`\text{Var}[q_i k_i] = \mathbb{E}[q_i^2 k_i^2] = \mathbb{E}[q_i^2] \cdot \mathbb{E}[k_i^2] = \sigma^2 \cdot \sigma^2 = \sigma^4`$

由独立性，$`d`$ 项之和的方差：

$`\boxed{\text{Var}[\mathbf{q} \cdot \mathbf{k}] = d \cdot \sigma^4}`$

**问题所在**

在前述独立、零均值、同方差假设下，取 $`d=512,\sigma=1`$，点积的标准差约为 22.6。分数变大，注意力就一定集中吗？

把同一个常数加到所有分数上，Softmax 的分子和分母会同时乘上相同的因子。因此 $`(20,20)`$ 的两个权重都是 $`1/2`$，而 $`(20,0)`$ 的第一项权重约为 $`0.999999998`$。决定集中程度的是分数差。一个分数远超其余分数时，Softmax 的雅可比 $`\mathrm{diag}(p)-pp^\top`$ 趋近零。

**缩放因子的推导**

考虑 $`s_d=d^{-\alpha}q^\top k`$。在上述模型下，
```math
\mathrm{Var}(s_d)=d^{1-2\alpha}\sigma^4.
```
当 $`\sigma\gt 0`$ 固定，在这族幂次缩放中，只有 $`\alpha=1/2`$ 能使方差与维度无关。此时方差为 $`\sigma^4`$。实际训练中的查询和键可能相关，缩放的效果还需结合分数差和训练表现判断。

> **结论的边界**：$`\mathrm{Var}(q^\top k)\approx d_k\sigma_q^2\sigma_k^2`$ 的推导要求 $`q_i,k_i`$ **逐分量独立、零均值、方差固定**；除以 $`\sqrt{d_k}`$ 后标准差回到 $`\sigma_q\sigma_k`$ 量级（方差 $`\sigma_q^2\sigma_k^2`$）。若 $`q,k`$ 由同一输入经相关变换得到、经过 LayerNorm/$`q`$-$`k`$ 归一化或低秩投影，实际方差与最优缩放可不同，故 $`1/\sqrt{d_k}`$ 是**解析启发式**（L3），不是最优性定理；"防止 softmax 饱和"是动机性解释，非线性与训练动态会改变 logit 尺度。

#### Attention 完整公式的逐步推导
从检索问题出发，每一步都有数学约束驱动：

**步骤1：线性投影**（将输入分离为 Query, Key, Value）

$`Q = XW_Q, \quad K = XW_K, \quad V = XW_V`$

其中 $`X \in \mathbb{R}^{n \times d_{model}}`$ 是输入序列，$`W_Q, W_K, W_V \in \mathbb{R}^{d_{model} \times d}`$ 是可学习投影矩阵。

**动机**：输入向量同时充当"查询者"和"被查询者"是低效的。通过线性投影将其分为三个角色（Query、Key、Value），允许模型学习不同的匹配和输出子空间。

**步骤2：相似度计算**（由定理5.1推导）

$`\text{Score}(Q, K) = QK^T`$

**步骤3：缩放**（由定理5.2推导）

$`\text{Scaled Score} = \frac{QK^T}{\sqrt{d}}`$

**步骤4：归一化为概率权重**（由第6章推导）

$`A = \text{Softmax}\left(\frac{QK^T}{\sqrt{d}}\right)`$

**步骤5：加权聚合 Value**

$`\text{Output} = AV`$

整合为著名的 Attention 公式：

$`\boxed{\text{Attention}(Q, K, V) = \text{Softmax}\left(\frac{QK^T}{\sqrt{d}}\right) V}`$

> **数值配图**：[ch05_attention.py](../code/ch05_attention.py) 的独立实验展示双向/因果注意力权重与 $`1/\sqrt{d}`$ 缩放在不同维度下对 logit 分布的影响，对应定理 5.1、5.2 的双线性评分与方差分析条件。
>
> ![图 07-05_01：注意力权重与缩放因子的分布效应](../figures/fig_07_05_01.png)

### 5.5 代码
```python
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# 代码5.1：从零实现单头 Attention
# ============================================================

def softmax(x, axis=-1):
    """数值稳定的 Softmax"""
    x_max = np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x - x_max)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)

def attention(Q, K, V, mask=None):
    """
    单头 Attention 的 NumPy 实现。
    
    参数：
        Q: (n, d) 的 Query 矩阵
        K: (m, d) 的 Key 矩阵
        V: (m, d_v) 的 Value 矩阵
        mask: (n, m) 的掩码矩阵（可选，用于因果注意力）
    
    返回：
        output: (n, d_v) 的输出矩阵
        attn_weights: (n, m) 的注意力权重矩阵
    """
    d = Q.shape[-1]
    
    # 步骤1：计算相似度分数
    scores = Q @ K.T  # (n, m)
    
    # 步骤2：缩放（定理5.2）
    scores = scores / np.sqrt(d)
    
    # 步骤3：因果掩码（可选，用于自回归模型）
    if mask is not None:
        scores = scores + mask * (-1e9)  # 用极小值代替 -inf，避免数值问题
    
    # 步骤4：Softmax 归一化
    attn_weights = softmax(scores, axis=-1)  # (n, m)
    
    # 步骤5：加权聚合 Value
    output = attn_weights @ V  # (n, d_v)
    
    return output, attn_weights

# ============================================================
# 代码5.2：可视化注意力权重矩阵
# ============================================================

# 模拟一个简单句子的词嵌入
np.random.seed(42)
words = ["猫", "坐", "在", "垫子", "上", "。"]
n = len(words)
d = 8  # 为演示使用小维度

# 生成可学习的投影矩阵
d_model = 8
W_Q = np.random.randn(d_model, d) * 0.1
W_K = np.random.randn(d_model, d) * 0.1
W_V = np.random.randn(d_model, d) * 0.1

# 随机初始化词嵌入（作为输入）
X = np.random.randn(n, d_model) * 0.5

# 线性投影
Q = X @ W_Q  # (n, d)
K = X @ W_K  # (n, d)
V = X @ W_V  # (n, d)

# 计算注意力（无掩码：双向注意力）
output, attn_weights = attention(Q, K, V)

# 因果注意力掩码（下三角为0，上三角为-inf）
causal_mask = np.triu(np.ones((n, n)), k=1)  # 上三角
output_causal, attn_weights_causal = attention(Q, K, V, mask=causal_mask)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# 图1：双向注意力权重
im1 = axes[0].imshow(attn_weights, cmap='Blues', vmin=0, vmax=1)
axes[0].set_xticks(range(n))
axes[0].set_yticks(range(n))
axes[0].set_xticklabels(words)
axes[0].set_yticklabels(words)
axes[0].set_title('双向注意力权重\n（行为Query，列为Key）')
plt.colorbar(im1, ax=axes[0])
for i in range(n):
    for j in range(n):
        axes[0].text(j, i, f'{attn_weights[i,j]:.2f}', 
                    ha='center', va='center', fontsize=7)

# 图2：因果（单向）注意力权重
im2 = axes[1].imshow(attn_weights_causal, cmap='Blues', vmin=0, vmax=1)
axes[1].set_xticks(range(n))
axes[1].set_yticks(range(n))
axes[1].set_xticklabels(words)
axes[1].set_yticklabels(words)
axes[1].set_title('因果注意力权重\n（未来词被掩码）')
plt.colorbar(im2, ax=axes[1])

# 图3：有无缩放因子的 Softmax 输出对比
d_values = [8, 64, 512]
x_vals = np.linspace(-3, 3, 100)
for d_val in d_values:
    # 生成d维随机向量，计算典型的点积分布
    n_samples = 10000
    u = np.random.randn(n_samples, d_val)
    v = np.random.randn(n_samples, d_val)
    dot_products = np.sum(u * v, axis=1)
    axes[2].hist(dot_products / np.sqrt(d_val), bins=50, alpha=0.5, 
                density=True, label=f'd={d_val}（缩放后）')

axes[2].set_xlabel('点积值（缩放后）')
axes[2].set_ylabel('概率密度')
axes[2].set_title('缩放因子 1/√d 的效果\n（不同维度下，缩放后分布收敛）')
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('ch05_attention.png', dpi=150, bbox_inches='tight')
plt.show()

# 验证缩放前后的 Softmax 行为
print("\n=== 缩放因子对 Softmax 的影响 ===")
for d_val in [8, 64, 512]:
    u = np.random.randn(d_val)
    v_list = [np.random.randn(d_val) for _ in range(10)]
    
    # 无缩放
    scores_raw = [np.dot(u, v) for v in v_list]
    softmax_raw = softmax(np.array(scores_raw))
    
    # 有缩放
    scores_scaled = [np.dot(u, v) / np.sqrt(d_val) for v in v_list]
    softmax_scaled = softmax(np.array(scores_scaled))
    
    print(f"\nd={d_val}:")
    print(f"  无缩放：max权重={max(softmax_raw):.4f}, 熵={-sum(p*np.log(p+1e-10) for p in softmax_raw):.4f}")
    print(f"  有缩放：max权重={max(softmax_scaled):.4f}, 熵={-sum(p*np.log(p+1e-10) for p in softmax_scaled):.4f}")
```

### 5.6 当下最新研究与进展
**注意力可解释性的重新审视**

2024年的研究（如Anthropic的"词（Token）电路"分析）发现，注意力机制的真正行为远比权重矩阵显示的复杂。某些注意力头实现了可解释的功能（如指代消解、句法依存关系传递），但大多数注意力头执行的是难以用人类语言描述的复杂运算。

**线性注意力**

标准注意力的 $`O(n^2)`$ 复杂度是长序列处理的瓶颈。线性注意力通过核函数近似（将 Softmax 近似为 $`\phi(q)^T \phi(k)`$），将复杂度降为 $`O(n)`$，但以牺牲一定的准确性为代价。目前线性注意力在实际预训练中仍无法匹配标准注意力的质量。

**开放问题**

> **Attention机制是否有更优雅的数学替代形式？**
>

Mamba（基于状态空间模型）、RWKV（线性RNN）等架构正在尝试回答这个问题。

### 5.7 前沿进展：连续化 Softmax Attention 与测度论视角

**从计数测度到连续测度：Attention 的概率论本质**

换上测度论的眼镜重新审视标准 Attention，会发现一个深刻的事实：softmax 是**指数族分布（Gibbs 测度）在计数测度下的归一化**。给定查询向量 $`\mathbf{q}`$ 与 $`n`$ 个键 $`\mathbf{k}_i`$，打分 $`a_i = \mathbf{q} \cdot \mathbf{k}_i`$，注意力权重

```math
w_i = \frac{e^{a_i}}{\sum_j e^{a_j}}, \quad \text{输出} \quad \mathbf{o} = \sum_i w_i \mathbf{v}_i
```

整个机制的"概率性"完全是离散的——在有限 token 集合上构造了一个原子概率测度，输出是价值函数 $`\mathbf{v}`$ 在该测度下的期望。

**连续化：把求和换成积分**

对这个形式最自然的推广，是将 token 序列视为连续场（位置 $`s \in [0, t]`$），键与值视为场上的可测函数，求和改为积分：

```math
\mathbf{o}_t = \frac{\int_0^t e^{\mathbf{q}_t \cdot \mathbf{k}(s)} \mathbf{v}(s) \, ds}{\int_0^t e^{\mathbf{q}_t \cdot \mathbf{k}(s)} \, ds}
```

其中非整数点的 $`\mathbf{k}(s), \mathbf{v}(s)`$ 定义为相邻整数点之间的**线性插值**。测度论视角下，这是以 Lebesgue 测度为基底的**绝对连续**概率测度——注意力权重不再是概率质量，而是概率密度，即对基测度的 Radon–Nikodym 导数。

**一个漂亮的数学事实**：离散 softmax 是连续 softmax 的蒙特卡洛近似——把 token 看作从连续场中采样出的有限点集，计数测度恰是基测度的经验测度。数学上"连续版"是更基本的对象，"离散版"是它的近似。

**闭式求解：引入 $`\varphi_1`$ 与 $`\varphi_2`$ 函数**

要实际使用连续化形式，必须把积分显式算出。利用积分的可加性，只需逐段计算 $`\int_{i-1}^i`$。记 $`a_{t,i} = \mathbf{q}_t \cdot \mathbf{k}_i`$，$`\delta_{t,i} = a_{t,i} - a_{t,i-1}`$，定义

```math
\varphi_1(x) \triangleq \int_0^1 e^{sx} \, ds = \frac{e^x - 1}{x}, \quad \varphi_2(x) \triangleq \int_0^1 e^{sx}(1-s) \, ds = \frac{e^x - 1 - x}{x^2}
```

（$`x=0`$ 时取极限，$`\varphi_1(0)=1`$，$`\varphi_2(0)=1/2`$。）它们满足恒等式 $`\varphi_1(x) - \varphi_2(x) = e^x \varphi_2(-x)`$。

代入并化简后，连续化 attention 的最终结果具有惊人的简洁形式：

```math
\boxed{\mathbf{o}_t = \frac{\sum_{i=0}^t e^{a_{t,i} + b_{t,i}} \mathbf{v}_i}{\sum_{i=0}^t e^{a_{t,i} + b_{t,i}}}}
```

这与标准 softmax attention 形式完全相同，唯一的差别是每个 logit $`a_{t,i}`$ 上叠加了一个修正项 $`b_{t,i}`$：

```math
e^{b_{t,i}} = \begin{cases} \varphi_2(a_{t,1} - a_{t,0}) & i = 0 \\ \varphi_2(a_{t,i-1} - a_{t,i}) + \varphi_2(a_{t,i+1} - a_{t,i}) & 1 \leq i \leq t-1 \\ \varphi_2(a_{t,t-1} - a_{t,t}) & i = t \end{cases}
```

**关键洞察：连续化 = 给 Attention 矩阵加 Short Conv**

对 $`b_{t,i}`$ 做泰勒展开，其主导项是

```math
b_{t,i} = \frac{a_{t,i-1} + a_{t,i+1} - 2a_{t,i}}{6} + O(\delta^3)
```

而 $`a_{t,i-1} + a_{t,i+1} - 2a_{t,i}`$ 正是 $`a_{t,i}`$ 的**二阶差分**，属于一种简单的 Short Conv 运算。所以，连续化 Softmax Attention 在数学上等价于对 Attention 分数矩阵施加一个局域卷积修正——这正是"连续化—离散化"范式屡试不爽的原因：它自动诱导出局域先验。

**实验的沉默：换测度，零增益**

然而实验给出了一个反直觉的结果：把离散 softmax 换成连续形式，在自然语言任务上**没有带来性能增益**。连续化引入的局域先验无法完全取代位置编码（不加 RoPE 时明显差于标准 attention + RoPE）；即使都加 RoPE，连续化版本前期略优，但训练结束时两者基本重合，优势消失。

> **代码文件**：[ch05_continuum_attention.py](../code/ch05_continuum_attention.py)
> **环境要求**：需要安装依赖包：`pip install numpy matplotlib`

运行代码可验证：
- 恒等式 $`\varphi_1(x) - \varphi_2(x) = e^x \varphi_2(-x)`$ 数值精度达 $`10^{-12}`$
- 闭式解与数值积分的输出误差仅 $`10^{-10}`$ 量级
- $`b_{t,i}`$ 的精确值与二阶差分近似高度吻合

![fig_07_05_continuum_phi.png](../figures/fig_07_05_continuum_phi.png)

![fig_07_05_continuum_second_diff.png](../figures/fig_07_05_continuum_second_diff.png)

![fig_07_05_continuum_vs_standard.png](../figures/fig_07_05_continuum_vs_standard.png)

**更深的追问：为什么换测度没有增益？**

这个"零增益"结果逼出了一个本质问题：智能对微观概率形式到底有多敏感？从重整化群的普适类思想看，测度形式的差别是典型的**无关算符**——在粗粒化尺度上被系统性冲刷掉。连续与离散 attention 同属一个普适类，对比它们的微观实现自然看不到宏观差异。这一观察将我们引向更宏大的问题：智能的真正分界不在微观概率形式，而在系统在相图中的位置（参见终章"开放问题①"）。

### 5.8 前沿进展：平均之路——从 Attention 到 TTT、DeltaNet 与 MesaNet

5.6 节提到线性注意力"以准确性换复杂度"，但那是一个笼统的说法。苏剑林在《平均之路：从 Attention 到 TTT》中给出了一条可逐段核算代价的推导：不从"近似 softmax"出发，而是从**把 $`v_i`$ 看作条件分布的期望**出发，用三次平均（外加一次流式更新）把 Softmax Attention 一步步化成线性 RNN，并让 DeltaNet、MesaNet 作为特例自然浮现。

**第一步：把点值换成分布期望**

标准注意力每个查询都要与它之前的全部 $`(k_i,v_i)`$ 配对求和，这是平方复杂度的根源，也是 Decode 阶段 KV Cache 的负担。先做一个"看似多余"的推广：

```math
\mathbf{o}=\sum_{i=1}^{n}a_i\mathbf{v}_i \;\longrightarrow\; \mathbf{o}=\sum_{i=1}^{n}a_i\int p(\mathbf{v}\mid\mathbf{k}_i)\,\mathbf{v}\,d\mathbf{v}=\sum_{i=1}^{n}a_i\,\mathbb{E}_{p(\mathbf{v}\mid\mathbf{k}_i)}[\mathbf{v}]
```

取狄拉克分布 $`p(\mathbf{v}\mid\mathbf{k}_i)=\delta(\mathbf{v}-\mathbf{v}_i)`$ 就退回原始公式，所以这确实是一个推广。压缩的做法是取条件正态分布

```math
p(\mathbf{v}\mid\mathbf{k}_i)=\mathcal{N}\big(\mathbf{v};\boldsymbol{\mu}_W(\mathbf{k}_i),\sigma^2\mathbf{I}\big)
```

于是 $`\mathbf{o}=\sum_i a_i\boldsymbol{\mu}_W(\mathbf{k}_i)`$。此时只需缓存 $`K`$，$`V`$ 由 $`\boldsymbol{\mu}_W(\mathbf{k}_i)`$ 即时算出——**KV Cache 直接减半**。协方差无须建模，因为最终只用到均值向量。

**第二步：流式更新，把增量信息压进 $`W`$**

把 $`(k_t,v_t)`$ 视为依次到达的训练数据，用最大似然训练 $`\boldsymbol{\mu}_W`$，即最小化负对数似然

```math
\ell(W_{t-1};\mathbf{k}_t,\mathbf{v}_t)=\tfrac{1}{2}\big\|\mathbf{v}_t-\boldsymbol{\mu}_W(\mathbf{k}_t)\big\|^2,\qquad W_t=W_{t-1}-\eta_t\nabla_W\,\ell(W_{t-1};\mathbf{k}_t,\mathbf{v}_t)
```

这就形成一个以 $`W`$ 为状态变量的 RNN：$`W`$ 不断修正自己以提升"由 $`k`$ 预测 $`v`$"的能力，本质上是把 $`v`$ 相对 $`k`$ 的**增量信息**压进有限维参数。该递归与 TTT（Test-Time Training）完全同构，只是推导的出发点换成了"给 KV Cache 减负"。

**第三步：两次平均，把 $`K`$ 也消掉**

此时 $`K`$ 仍在，式 $`\mathbf{o}=\sum_i a_i\boldsymbol{\mu}_W(\mathbf{k}_i)`$ 依旧具有 Softmax Attention 的形式。先做平均场近似

```math
\sum_{i=1}^{n}a_i\boldsymbol{\mu}_W(\mathbf{k}_i)\approx\boldsymbol{\mu}_W\Big(\sum_{i=1}^{n}a_i\mathbf{k}_i\Big)
```

这一步把 attention 从**输出端**搬到了**输入端**。再假设键近似各向同性、其垂直于 $`q`$ 的分量加权平均为零，即 $`\sum_i a_i\mathbf{k}_i\approx\lambda\mathbf{q}`$，把 $`\lambda`$ 吸收进 $`q`$，就得到干净的

```math
\mathbf{o}=\boldsymbol{\mu}_W(\mathbf{q})
```

至此完整的 $`K,V`$ 全部消失，模型退化为以 $`q,(k_1,v_1),\dots,(k_n,v_n)`$ 为输入、以 $`W`$ 为状态的 $`O(n)`$ RNN。

**代价核算**

| 步骤 | 放弃 | 换得 |
|:---|:---|:---|
| ① 分布估计 | $`(\mathbf{k}_i,\mathbf{v}_i)`$ 硬配对的拟合能力 | 消去 V Cache，缓存减半 |
| ② 流式更新 | 一次前向的完全并行（变为顺序 RNN） | Token 间交互、常数状态 |
| ③ 平均场 | 输入端的精确非线性 | 计算位置从输出移到输入（多层堆叠可补偿） |
| ④ 加权平均 | $`\mathbf{K}=\mathbf{V}`$ 时对 token 的区分能力 | $`O(n)`$ 线性复杂度 |

①、②、③ 三步大致"半斤八两"，**真正的漏洞在第四步**：$`\mathbf{K}=\mathbf{V}`$ 的 MQA（如 MLA、DSV4）恰恰靠 $`\sum_i a_i\mathbf{k}_i`$ 携带 token 信息，它显然不可能等价于 $`\lambda\mathbf{q}`$，否则模型就无法建模 token 间的交互。所以实践中必须周期性补回 Softmax Attention——这正是当前 Hybrid 架构的数学理由，而不是工程上的妥协。

**线性落点：DeltaNet 与 MesaNet**

把 $`\boldsymbol{\mu}_W(\mathbf{k})=W\mathbf{k}`$，流式更新退化为著名的 Delta Rule：

```math
W_t=W_{t-1}-\eta_t\big(W_{t-1}\mathbf{k}_t-\mathbf{v}_t\big)\mathbf{k}_t^\top,\qquad \mathbf{o}_t=W_t\mathbf{q}_t
```

这就是 **DeltaNet**。注意线性情形下平均场 $`\sum_i a_iW\mathbf{k}_i=W\sum_i a_i\mathbf{k}_i`$ 是**精确恒等式**，不再只是近似。再进一步，线性回归可以直接求解析解而无需 SGD：

```math
G_t=G_{t-1}+\mathbf{v}_t\mathbf{k}_t^\top,\quad H_t=H_{t-1}+\mathbf{k}_t\mathbf{k}_t^\top,\quad \mathbf{o}_t=G_tH_t^{-1}\mathbf{q}_t
```

给 $`G,H`$ 补上 Decay 即 **MesaNet**。它的迭代只是 Vanilla Linear Attention，比 Delta Rule 简单，代价是状态量从 $`d_kd_v`$ 增至 $`d_kd_v+d_k^2`$（变为 $`1+d_k/d_v`$ 倍）——这说明 Vanilla Linear Attention 只有加大状态，才有机会追平 Delta 系列。

> **代码文件**：[ch05_avgpath_attention_ttt.py](../code/ch05_avgpath_attention_ttt.py)
> **环境要求**：需要安装依赖包：`pip install numpy matplotlib`

**实验一：误差在哪一步爆发**

在 $`v\approx Ak`$ 的近线性数据上按四阶段链式计算输出误差（图 1）：

- 线性 $`\boldsymbol{\mu}_W`$：阶段 1/2 相对误差 $`4.5\times10^{-8}`$，两阶段之差 $`6\times10^{-17}`$，验证了平均场是恒等式；阶段 3 跳到 $`5.2\times10^{-2}`$
- 非线性 $`\boldsymbol{\mu}_W`$（MLP）：阶段 1/2 为 $`4.4\times10^{-5}`$，阶段 3 为 $`6.2\times10^{-2}`$

也就是说，**误差几乎全部由最后一步"输入换成 $`\lambda q`$"贡献**，这与上文的定性分析完全吻合。

**实验二：第四步假设到底有多离谱**

- 令 $`\boldsymbol{\mu}_W(\mathbf{k})=W\mathbf{k}+\alpha\tanh(W\mathbf{k})`$：$`\alpha=0`$ 时平均场误差 $`1.1\times10^{-16}`$（机器精度），$`\alpha=0.25`$ 时即升至 $`8.8\times10^{-5}`$——平均场的精确性严格依赖线性。
- 对各向同性随机键，$`\sum_i a_i\mathbf{k}_i`$ 与 $`\lambda\mathbf{q}`$ 的相对残差在 $`n=8\to512`$ 区间始终维持在 $`0.82\sim0.96`$，**不随 $`n`$ 增大而消失**：垂直于 $`q`$ 的分量并非可以忽略的小量。
- 在 $`\mathbf{K}=\mathbf{V}`$（MQA）场景下，$`\cos(\text{Attention 输出},\lambda\mathbf{q})`$ 的均值仅 $`0.60`$，输出与 $`\lambda\mathbf{q}`$ 连方向都不一致。

**实验三：压缩的收益与遗忘的代价**

$`n=128`$、$`d=d_v=16`$ 的键值检索任务，查询位置距序列末尾 $`k`$ 个 token（$`k=0`$ 即最新 token）：

| 距末尾距离 | Full Attention | DeltaNet | MesaNet | TTT-MLP |
|:---:|:---:|:---:|:---:|:---:|
| 0 | 0.004 | 0.000 | 0.939 | 0.789 |
| 8 | 0.008 | 0.926 | 0.974 | 0.910 |
| 64 | 0.009 | 1.530 | 0.934 | 1.038 |

- 标准注意力的误差与距离无关，近似为 $`0`$；
- DeltaNet 对最新 pair 精确（距离为 $`0`$ 时误差为 $`0`$，因为 Delta Rule 恰好把最后一次写入做成了"精确覆盖"），但随距离单调恶化；
- MesaNet 的等权最小二乘状态没有近因偏置，对所有距离一视同仁地平均，误差稳定在 $`0.94`$ 左右；
- 每层推理状态：$`n=128`$ 时标准 Attention 的 KV Cache 为 $`2dn=4096`$ 个浮点数，DeltaNet 为 $`dd_v=256`$，MesaNet 为 $`512`$。

**一句话总结**：平均之路把 $`O(n^2)`$ 的检索换成了 $`O(1)`$ 的状态，代价是**远距离的键值绑定会被后续写入覆盖**。这与 5.7 节的结论互为镜像——5.7 说微观层面换测度无关紧要，5.8 说宏观层面"压缩率/状态大小"才是决定能力的量。这也解释了为什么当今架构普遍采用"少量全注意力层 + 大量线性层"的 Hybrid 形态。

![fig_07_05_avgpath_chain.png](../figures/fig_07_05_avgpath_chain.png)

![fig_07_05_avgpath_meanfield.png](../figures/fig_07_05_avgpath_meanfield.png)

![fig_07_05_avgpath_recall.png](../figures/fig_07_05_avgpath_recall.png)

---

### 5.9 前沿进展：GDN2 的稳定性危机——更新矩阵的谱范数解析式

5.8 节把线性注意力的演化归结为"用回归解压缩状态"，DeltaNet 的更新矩阵 $`I-\eta kk^\top`$ 在其中扮演核心角色。它的稳定性来自一个漂亮的事实：只要 $`\eta\le2`$ 且 $`k`$ 做 L2 归一化，$`\|I-\eta kk^\top\|_2\le1`$，连乘积不会爆炸。后续的 GDN、KDA 都沿用了这一设置。而 GDN2 试图把更新矩阵一般化为 $`I-\eta jk^\top`$（RWKV7 也有类似选择），让"读方向"与"写方向"解耦。苏剑林《如何让GDN2更稳定一些？》给出了一个简洁的否定结论：**只要 $`j\ne k`$，这个矩阵的谱范数就严格大于 1，稳定性失去理论保证**。

**问题的形式化。** GDN2 的递归为

```math
S_t=S_{t-1}D_t\big(I-\eta_t j_tk_t^\top\big)+\eta_t v_tk_t^\top,
```

其中 $`j_t,k_t\in\mathbb{R}^d`$，$`\eta_t\ge0`$，$`D_t`$ 是对角元在 $`[0,1]`$ 内的遗忘矩阵。KDA 对应 $`j_t=k_t`$，GDN 进一步对应 $`D_t=\gamma_t I`$。展开递归会出现 $`\prod_t D_t(I-\eta_tj_tk_t^\top)`$，要保证数值稳定，自然希望

```math
\big\|D_t(I-\eta_t j_tk_t^\top)\big\|_2\le1.
```

由于 $`\|D_t\|_2\le1`$（对角元不超过 1），一个充分条件是 $`\|I-\eta jk^\top\|_2\le1`$。

**谱范数的解析式。** 不妨设 $`j,k`$ 已归一化（范数可吸收进 $`\eta`$），记 $`c=j^\top k`$、$`A=I-\eta jk^\top`$，则

```math
\boxed{\ \|A\|_2=\frac{\eta+\sqrt{\eta^2-4\eta c+4}}{2}\ }
```

证明的关键是把 $`j,k`$ 正交化为 $`u_1=k`$、$`u_2=(j-ck)/\sqrt{1-c^2}`$，并扩充为正交基 $`U`$。与 $`j,k`$ 都正交的方向上 $`A`$ 是恒等映射，故非平凡奇异值只来自 $`2\times2`$ 的块

```math
B=U_1^\top AU_1=\begin{pmatrix}1-\eta c & 0\\ -\eta\sqrt{1-c^2} & 1\end{pmatrix}.
```

由 $`\sigma_1^2+\sigma_2^2=\|B\|_F^2=\eta^2-2\eta c+2`$ 与 $`\sigma_1\sigma_2=|\det B|=|1-\eta c|`$ 解出 $`\sigma_1`$，即得上式。

**推论：非共线必然失控。** 因为 $`c\in[-1,1]`$，当 $`c\lt 1`$、$`\eta\gt 0`$ 时

```math
\|A\|_2\gt \frac{\eta+\sqrt{\eta^2-4\eta+4}}{2}=\frac{\eta+|\eta-2|}{2}=\max(\eta,2)-1\ge1.
```

于是

```math
\|I-\eta jk^\top\|_2\le1\iff j=k\ \text{且}\ \eta\le2\quad(\text{或}\ \eta=0).
```

**换句话说，GDN2 想扩展的那个区间（$`j\ne k`$）恰恰是稳定性无法保证的区间**；而退回到 $`j=k`$ 就变回了 KDA，推广的意义也就没了。文章给出了两条"以最小改动换稳定"的修补。

**修补一：裁剪遗忘门。** 实际中 $`D`$ 的衰减大概率能把 $`\|DA\|_2`$ 压到 1 以下，但那是概率而非保证。既然 $`A`$ 的谱范数有闭式解 $`\rho=\|A\|_2`$，就直接对 $`D`$ 做谱裁剪：

```math
DA\ \longleftarrow\ \min(D,1/\rho)\,A.
```

由于 $`\|D\|_2=\max_i D_{ii}`$，裁剪后 $`\|D\|_2\le1/\rho`$，必有 $`\|DA\|_2\le1`$。它只改动 $`D`$ 中大于 $`1/\rho`$ 的对角元，而实践中 $`\eta`$ 通常不大、$`1/\rho`$ 不会明显小于 1，所以改动面很小；并且 $`\rho`$ 与 $`\min(D,1/\rho)`$ 都是 Token-wise 运算，可与 RNN 算子融合，几乎不增加开销。

**修补二：修改 $`j`$ 本身。** 反过来也可以把 $`A`$ 压到 $`1/\|D\|_2`$ 以下。把 $`\eta`$ 吸收进 $`j`$，记 $`\gamma_{\max}=\max_i D_{ii}`$，此时

```math
\|A\|_2=\|I-jk^\top\|_2=\frac{\|j\|+\sqrt{\|j\|^2-4c+4}}{2}.
```

在**保持 $`j_*^\top k=c`$**（即不改变 Delta Rule 的擦写率）的前提下，令 $`\|A_*\|_2\le\gamma_{\max}^{-1}`$，解得

```math
\|j_*\|\le\tau\triangleq(c-1)\gamma_{\max}+\gamma_{\max}^{-1}.
```

满足 $`j_*^\top k=c`$ 的向量构成直线 $`j_*=ck+\lambda(j-ck)`$，其模长为 $`\sqrt{c^2+\lambda^2(\|j\|^2-c^2)}`$，截断到 $`\tau`$ 即

```math
\lambda^*=\min\left(1,\ \sqrt{\frac{\tau^2-c^2}{\|j\|^2-c^2}}\right).
```

这个解最妙的地方在 $`\gamma_{\max}=1`$ 的极限：此时 $`\tau=c`$、$`\lambda^*=0`$，$`j_*=ck`$ 退化为 KDA——**修补方案保底就是一个 KDA**，不会比现有稳定架构更差。该方案要求 $`\tau\ge c`$（充分条件是 $`c\ge0`$），GDN2 通过把 $`j`$ 参数化为 $`k\odot b,\ b\in[0,1]^d`$ 来保证这一点，因而自洽。

> **代码文件**：[ch05_gdn2_stability.py](../code/ch05_gdn2_stability.py)
> **环境要求**：需要安装依赖包：`pip install numpy matplotlib`

代码对上述每个环节做了数值核验：
- **谱范数公式**：30 组 $`(c,\eta)`$ 上解析式与 SVD 数值结果的最大误差 **$`1.78\times10^{-15}`$**；$`c=1,\eta=2`$ 时 $`\rho=1.000000`$（KDA 临界），$`c=0.9,\eta=1`$ 时 $`\rho=1.0916\gt 1`$；
- **D 裁剪**：随机采样 3000 组 $`(D,A)`$，裁剪前 $`\max\|DA\|_2=2.6626`$，裁剪后 **$`0.9976\le1`$**，充分性成立；
- **$`j`$ 修补**：$`c=0.5`$ 时，$`\gamma_{\max}=1.00,0.95,0.90,0.85`$ 对应 $`\lambda^*=0,0.3340,0.4994,0.6478`$，修补后的 $`\rho`$ 分别精确等于 $`1.0000,1.0526,1.1111,1.1765`$，即**刚好贴住 $`1/\gamma_{\max}`$**，且 $`j_*^\top k=0.5000`$ 始终保持不变；
- **连乘积**：取 $`c=-0.2`$（$`j`$ 与 $`k`$ 反向，$`A`$ 存在大于 1 的特征值 $`1.2`$），200 步后 KDA 的谱范数稳定在 **1.0000**，未修补的 GDN2 增长到 **$`3.429\times10^{16}`$**（$`\rho=1.7042`$），而 D 裁剪版本始终受控。

![fig_07_05_gdn2_stability.png](../figures/fig_07_05_gdn2_stability.png)

把这一节接回 5.8 节会看到一个架构设计的普遍规律：**每一次"解耦"都在向稳定性借债**。$`j=k`$ 时读方向与写方向绑定，换来 $`\|A\|_2\le1`$ 的免费保证；$`j\ne k`$ 时表达力更强，代价是必须额外维护谱范数约束。GDN2 的两条修补本质上都是"用一次 Token-wise 的标量裁剪，把借来的自由度还回去一部分"。这也与 5.7 节"测度无关"的结论形成对照：微观上换什么测度都不影响表达，但宏观上每增加一个自由度，就要在数值稳定性上付出可计算的代价。

---

### 5.10 前沿进展：LogSumExp 与 Softmax 的泰勒展开

5.6 节说线性注意力"以准确性换复杂度"，但没说清"近似"到底近似在哪一步。苏剑林《LogSumExp和Softmax的泰勒展开》给了一个干净的答案：不必近似 $`e^{q\cdot k}`$ 再归一化，可以直接对**归一化之后的 Softmax** 做级数展开，而 Softmax 恰好是 LogSumExp 的梯度。

**记号与恒等式。** 对 $`x=(x_1,\dots,x_n)\in\mathbb{R}^n`$，记 $`\bar x=\frac1n\sum_i x_i`$，

```math
\mathrm{logsumexp}(x)=\log\sum_i e^{x_i},\qquad
\mathrm{softmax}(x)=\frac{e^x}{\sum_i e^{x_i}}=e^{x-\mathrm{logsumexp}(x)},
```

且有一个贯穿全节的恒等式

```math
\mathrm{softmax}(x)=\nabla_x\mathrm{logsumexp}(x).
```

**LogSumExp 的展开。** 令 $`y=x-\bar x`$（于是 $`\bar y=0`$），

```math
\mathrm{logsumexp}(x)=\log n+\bar x+\log\left(1+\frac{\overline{y^2}}{2}+\frac{\overline{y^3}}{6}+\cdots\right)
=\log n+\bar x+\frac{\overline{y^2}}{2}+\frac{\overline{y^3}}{6}+O(y^4).
```

这里 $`\overline{y^m}=\frac1n\sum_i y_i^m`$ 是**幂的平均**，不是平均的幂。偏置 $`\bar x`$ 只是一个化简技巧：不引入它也能得到等价结果，只是要把 $`y`$ 的各项显式展开。

**对展开式求梯度，就得到 Softmax 的展开。** 利用 $`\nabla_x\bar x=\frac1n\mathbf 1`$ 与 $`\nabla_x\overline{y^m}=\frac mn(y^{m-1}-\overline{y^{m-1}})`$，

```math
\boxed{\mathrm{softmax}(x)=\frac1n\left[\mathbf 1+y+\left(\frac{y^2}{2}-\frac{\overline{y^2}}{2}\right)
+\left(\frac{y^3}{6}-\frac{\overline{y^3}}{6}-\frac{\overline{y^2}\,y}{2}\right)+\cdots\right]}
```

每一项的均值都为零，所以**任意截断都保持分量之和为 1**；但截断会破坏非负性——二阶项 $`\frac12(y_i^2-\overline{y^2})`$ 在 $`|y_i|`$ 较小时可能为负。这一点在需要取对数的场合（如算熵）必须留意。

**应用一：块稀疏注意力的块打分。** MoBA 一类方法要把序列分块，并用一个"块分"决定是否跳过。块 $`B`$ 的自然打分是

```math
s_B=\log\sum_{t\in B}e^{q\cdot k_t}.
```

一阶近似给出 $`s_B\approx\log|B|+q\cdot\bar k_B`$，其中 $`\bar k_B`$ 是块内 Key 的均值——这正是 MoBA 用 Average Pooling 产生块内 Landmark 的经验做法。若嫌一阶太粗，二阶修正为

```math
s_B\approx\log|B|+q\cdot\bar k_B+\frac12q^\top\Sigma_Bq,\qquad
\Sigma_B=\frac1{|B|}\sum_{t\in B}(k_t-\bar k_B)(k_t-\bar k_B)^\top,
```

即加上块内协方差项；这与 SPLA 的高阶修正同源，HiLS 则进一步学习一个非等权的中心向量来取代 $`\bar k_B`$。

**应用二：把 Softmax Attention 线性化。** 记 $`x=(q\cdot k_1,\dots,q\cdot k_n)`$。一阶截断给出

```math
\mathrm{softmax}(x)_i\approx\frac1n+\frac1n q\cdot(k_i-\bar k),
```

代回注意力输出即得 Vanilla Linear Attention（VaLA）：以 $`\bar k`$ 为基准，相似度高于均值的 Token 加权、低于均值的减权。二阶截断为

```math
\frac1n\left[1+y_i+\frac{y_i^2-\overline{y^2}}{2}\right],\qquad y_i=q\cdot(k_i-\bar k),
```

其中 $`y_i^2=q^\top(k_i-\bar k)(k_i-\bar k)^\top q=\langle qq^\top,(k_i-\bar k)(k_i-\bar k)^\top\rangle_F`$，可以写成外积的内积。于是二阶近似仍是**线性注意力**（状态里多存一个二阶矩），与 Based 把 $`e^{q\cdot k}`$ 展开到二阶的做法类似，但出发点不同：Based 近似的是未归一化的指数，这里近似的是已经归一化的概率，因此不必再额外处理归一化因子。

**必然性**：Softmax 的线性化不是"换个核函数"的工程技巧，而是 $`\mathrm{softmax}=\nabla\mathrm{logsumexp}`$ 这一恒等式的级数截断。截断到几阶，就得到几阶的线性注意力；阶数越高，保留的交互项越多，状态也越大。

> **代码文件**：[ch05_softmax_taylor.py](../code/ch05_softmax_taylor.py)
> **环境要求**：需要安装依赖包：`pip install numpy matplotlib`

代码核验了三件事：

- **LogSumExp 展开**：在 logit 尺度 $`s=1`$ 时，一/二/三阶的最大误差分别为 $`1.79\times10^{-1}`$、$`1.78\times10^{-2}`$、$`1.63\times10^{-2}`$，二阶截断已把误差压下一个量级；
- **Softmax 展开**：同样条件下最大误差为 $`2.49\times10^{-2}`$、$`4.78\times10^{-3}`$、$`2.48\times10^{-3}`$；截断后的权重和恒为 1，但二阶、三阶在 logit 较大时都会出现负分量，验证了"保和但不保非负"的论断；
- **注意力逼近**：在 $`q`$ 尺度 0.5 时，一阶 VaLA 的相对误差为 0.545，二阶近似为 0.240；继续增大 logit，二阶近似因负分量迅速失效——这解释了为什么高阶线性注意力必须配合额外的非负化或归一化技巧。

![fig_07_05_softmax_taylor.png](../figures/fig_07_05_softmax_taylor.png)

### 5.11 前沿进展：把 Softmax Attention 线性化为 Gated DeltaNet

5.10 节的一阶/二阶截断得到的仍只是 VaLA 系线性注意力。一个自然的问题：能不能直接把 Softmax Attention 化成更强的 DeltaNet / GDN？苏剑林《将Softmax Attention线性化为Gated DeltaNet》给出的答案是肯定的，而且最终落点恰好是 **Gated DeltaNet**，不是基本 DeltaNet。

**起点：Softmax Attention 本身就是一个平方复杂度的 RNN。** 固定 $`q`$，记 $`\alpha_{t,i}=e^{q\cdot k_i}/Z_t`$、$`Z_t=\sum_{i\le t}e^{q\cdot k_i}`$，则

```math
o_t=\sum_{i=1}^t\alpha_{t,i}v_i
=\frac{Z_{t-1}o_{t-1}+e^{q\cdot k_t}v_t}{Z_t}
=o_{t-1}+\alpha_{t,t}(v_t-o_{t-1}).
```

这个递推是**精确**的，且增量 $`v_t-o_{t-1}`$ 已经带着 Delta Rule 的影子。但每个位置的 $`q`$ 不同，$`t`$ 个 $`q`$ 各要跑 $`1,\dots,t`$ 步，总复杂度 $`O(t^2)`$——所谓"平方复杂度的 RNN"。

**只近似对角线。** 若对全体 $`\alpha_{t,i}`$ 做一阶近似，就退回 5.10 的 VaLA；这里只近似对角线 $`\alpha_{t,t}`$：

```math
\alpha_{t,t}\approx\frac1t\left(1+q\cdot(k_t-\bar k_t)\right),
```

于是

```math
o_t\approx\left(1-\frac1t\right)o_{t-1}+\frac1t v_t+\frac1t(v_t-o_{t-1})(k_t-\bar k_t)^\top q.
```

为什么只近似对角线反而更准？因为 $`\alpha_{t,i}=\alpha_{i,i}\prod_{j=i+1}^{t}(1-\alpha_{j,j})`$。直接近似 $`\alpha_{t,i}`$ 相当于用 $`1+a+b`$ 近似 $`e^{a+b}`$；而分别近似每个 $`\alpha_{j,j}`$ 再相乘，相当于用 $`(1+a)(1+b)=1+a+b+ab`$，多保留了交叉项。

**分离迭代。** 为了把 $`q`$ 从递推中拿出来，寻找形如 $`o_t\approx A_tq+b_t`$ 的解（$`A_0=0,b_0=0`$）。代入得 $`b_t=(1-\frac1t)b_{t-1}+\frac1t v_t`$，即 $`b_t=\bar v_t`$；而

```math
A_t=\left(1-\frac1t\right)A_{t-1}+\frac1t\big(v_t-\bar v_{t-1}-A_{t-1}q\big)(k_t-\bar k_t)^\top
```

右端仍含 $`q`$，分离不彻底。最简单的处理是认为 $`q`$ 是小量直接舍去，得到的仍是 VaLA 的等价变形——绕了一圈没有前进。

**最小误差原则。** 更精确的做法是把残余的 $`q`$ 换成一个与 $`q`$ 无关的 $`c`$。误差是

```math
\alpha_{t,t}(q)\cdot\big(o_{t-1}(q)-o_{t-1}(c)\big).
```

这是一个乘积：$`\alpha_{t,t}(q)`$ 大时，后面的差必须小。于是取"极大极小"策略——先找让 $`\alpha_{t,t}(q)`$ 最大的方向，再在该处令误差为零。由一阶近似，最大化方向是 $`k_t-\bar k_t`$；在 $`q,k`$ 模长相当的假设下取

```math
q^*=k_t-\bar k_t.
```

代回 $`A_t`$ 的递推：

```math
A_t=A_{t-1}\left(\left(1-\frac1t\right)I-\frac1t(k_t-\bar k_t)(k_t-\bar k_t)^\top\right)
+\frac1t(v_t-\bar v_{t-1})(k_t-\bar k_t)^\top.
```

这正是 **Gated DeltaNet** 的形状。GDN 的标准写法是

```math
S_t=S_{t-1}\big(\alpha_t(I-\beta_tk_tk_t^\top)\big)+\beta_tv_tk_t^\top,
```

两者只差 $`\alpha_t`$ 乘在 $`I-\beta_tkk^\top`$ 上还是只乘在 $`I`$ 上，而这个差别可以相互转换。最终输出为 $`o_t=A_tq+\bar v_t`$。

**必然性**：Delta Rule 不是从外部"借来"的结构，而是 Softmax Attention 精确 RNN 形式的自然产物；把对角线做一阶近似、再按最小误差原则消去 $`q`$，得到的唯一落点就是 GDN。换句话说，**Softmax Attention 的线性化终点，天然带着遗忘门与 Delta 修正**。

> **代码文件**：[ch05_gdn_linearization.py](../code/ch05_gdn_linearization.py)
> **环境要求**：需要安装依赖包：`pip install numpy matplotlib`

代码做了三组数值核验：

- **精确 RNN 形式**：$`o_t=o_{t-1}+\alpha_{t,t}(v_t-o_{t-1})`$ 与直接计算 $`\sum_i\alpha_{t,i}v_i`$ 的最大误差为 $`6.29\times10^{-16}`$，确认递推是恒等变换；
- **GDN 逼近**：在 $`q`$ 与 $`k`$ 模长相当的设定下（$`q`$ 尺度 2.0，10 组随机序列 × 20 个 Query 平均），末端归一化误差 VaLA 为 0.894、GDN 为 0.770，**GDN 把误差降低约 13.8%**；若 $`q`$ 远小于 $`k`$，替换 $`q^*=k_t-\bar k_t`$ 反而变差——这说明 GDN 的优势依赖"模长相当"这一前提；
- **稳定性**：转移矩阵 $`P_t=(1-\frac1t)I-\frac1t(k_t-\bar k_t)(k_t-\bar k_t)^\top`$ 的谱范数随 $`t`$ 增大而趋近 1（早期因 $`(k_t-\bar k_t)`$ 的模长较大，可短暂超过 1），与 5.9 节"$`j=k`$ 且 $`\eta\le2`$ 时谱范数不超过 1"的结论在渐近意义下一致。

![fig_07_05_gdn_linearization.png](../figures/fig_07_05_gdn_linearization.png)

### 5.12 前沿进展：Attention Residuals——用层间注意力替代残差

ResNet 的残差写成 $`x_t=x_{t-1}+f_t(x_{t-1})`$。若记 $`y_t=f_t(x_{t-1})`$、$`y_0=x_0`$，则 $`x_t=y_0+\cdots+y_t`$，于是

```math
y_{t+1}=f_{t+1}\Big(\sum_{s=0}^{t}y_s\Big).
```

从 $`y`$ 的视角看，**残差连接就是对所有历史状态做等权求和**。一个自然的推广是换成加权求和：

```math
y_{t+1}=f_{t+1}\Big(\sum_{s=0}^{t}a_{t+1,s}y_s\Big),\qquad a_{t,s}\ge0,\quad\sum_{s=0}^{t}a_{t,s}=1.
```

这就是 Attention Residuals（AttnRes）：把"层间连接"变成"层间注意力"。两个约束各有理由：非负性保证同一 $`y_s`$ 对不同层的贡献同向，避免层间拉扯；归一化不损失表达力，因为 $`f`$ 前的 RMSNorm 满足 $`\mathrm{RMSNorm}(cx)=\mathrm{RMSNorm}(x)`$。

**HC/mHC 也是层间注意力。** Hyper-Connections 把状态扩到 $`k`$ 倍：

```math
X_t=H_{\text{res},t}X_{t-1}+H_{\text{post},t}f_t(H_{\text{pre},t}X_{t-1}).
```

展开后每个系数 $`H_{\text{pre},t+1}H_{\text{res},s+1}^{\leftarrow}H_{\text{post},s}`$ 都是 $`1\times1`$ 标量，因此 HC 同样是式中的加权和，可视作"旋转 90°"的 DeltaNet。但 tanh 激活下的连乘 $`H_{\text{res}}^{\leftarrow}`$ 有爆炸/坍缩风险，也无法保证非负；mHC 改用 Sigmoid 并交替归一化使 $`H_{\text{res}}`$ 双随机，才补上这些缺陷。

**Full AttnRes。** 直接用静态 query 做 Softmax：

```math
a_{t+1,s}\propto\exp\big(w_{t+1}\cdot\mathrm{RMSNorm}(y_s)\big),
```

其中 $`w_{t+1}`$ 可训练、与输入无关。静态 query 是关键：推理时 $`y_s`$ 一旦算出，就能提前计算所有 $`t\gt s`$ 的注意力权重，给 infra 留出调度空间。

**Block AttnRes。** Full 版是稠密层间连接，训练通信与显存开销大。把 Embedding 单独作为一块（Full 版的注意力矩阵显示模型偏爱 Embedding），其余每 $`m`$ 层压成一个 Block，块内求和、块间做注意力：

```math
y_{s:t}=\sum_{i=s}^{t}y_i,\qquad a_{t+1,b}\propto\exp\big(w_{t+1}\cdot\mathrm{RMSNorm}(y_{\text{block}_b})\big).
```

论文报告固定约 $`8`$ 个 Block 即可拿到大部分收益，额外开销约 $`5\%`$、收益约 $`25\%`$。矩阵视角下，Residuals、HC/mHC、Full AttnRes、Block AttnRes 都可写成同一个下三角注意力矩阵 $`A`$，区别只在元素取常数、线性系数还是 Softmax 权重。

> **代码文件**：[ch05_attnres.py](../code/ch05_attnres.py)
> **环境要求**：需要安装依赖包：`pip install numpy matplotlib`

代码构造 $`9`$ 个随深度漂移的状态，验证：

- Residuals 对应下三角全 $`1`$ 矩阵，Full AttnRes 对应行 Softmax 的下三角矩阵，二者输出差异明显；
- Block AttnRes 与 Full AttnRes 输出的余弦相似度随 Block 数增加而上升：$`1`$ 块时 $`0.163`$、$`3`$ 块时 $`0.705`$、$`5`$ 块及以上达到 $`1.000`$，说明**少量 Block 已足以覆盖 Full 版的主要收益**；
- 这也解释了为何 Block 版能以很小开销替代 Full 版：它保留了"所有历史状态的加权和"这一残差本质，只是把细粒度权重压缩成块级权重。

![fig_07_05_attnres.png](../figures/fig_07_05_attnres.png)

**必然性**：残差连接之所以有效，是因为它把"恒等映射"写进了计算图，使任意深度的梯度都能沿 $`y_0+\cdots+y_t`$ 直通。AttnRes 没有抛弃这一点，而是把固定的等权系数 $`a_{t,s}=1`$ 换成可学习的非负归一化系数——它仍然是"历史状态的凸组合"，因此仍覆盖残差这一特例。任何想超越残差的新连接，至少要在形式上包含"所有状态等权求和"，这正是 SWA 式稀疏化失败、而 Block 式压缩成功的原因。

---

### 5.13 前沿进展：Attention 真能"集中注意力"吗？——稀疏度视角

"低秩瓶颈"曾经被用来解释线性 Attention 不如标准 Attention，但这个理由对 Decoder 并不成立：因果掩码留下的下三角矩阵本身满秩。苏剑林《注意力机制真的可以"集中注意力"吗？》换了一个更贴近机制的角度——**Attention 矩阵能否任意稀疏**。能任意稀疏，才可能把权重集中到关键 token 上；存在稀疏度下限，就只能"平均用力"。

**稀疏度指标。** 对非负（乃至一般）的注意力权重向量 $`\boldsymbol{a}=(a_1,\dots,a_n)`$，用
```math
S(\boldsymbol{a})=\frac{\mathbb{E}[|a|]}{\sqrt{\mathbb{E}[a^2]}}
```
度量稀疏程度。它和熵一样在"均匀"时最大、在"一家独大"时趋近 $`0`$，但不要求 $`\boldsymbol{a}`$ 是归一化的概率分布，因此可以覆盖 GAU 的 $`\mathrm{relu}^2`$、L2 归一化 Attention 等非归一化情形。

**标准 Attention：可以任意稀疏。** 设 $`a_j\propto f(\boldsymbol{q}\cdot\boldsymbol{k}_j)`$，$`f=\exp`$，$`\boldsymbol{k}\sim\mathcal{N}(\boldsymbol{\mu},\sigma^2 I)`$。写 $`\boldsymbol{k}=\boldsymbol{\mu}+\sigma\boldsymbol{\varepsilon}`$，由各向同性可把 $`\boldsymbol{q}`$ 化为 $`(\|\boldsymbol{q}\|,0,\dots,0)`$，于是
```math
S(\boldsymbol{a})=\frac{\mathbb{E}_\varepsilon\left[e^{c+d\varepsilon}\right]}{\sqrt{\mathbb{E}_\varepsilon\left[e^{2c+2d\varepsilon}\right]}},\qquad c=\boldsymbol{q}\cdot\boldsymbol{\mu},\quad d=\sigma\|\boldsymbol{q}\|.
```
利用正态分布的矩母函数 $`\mathbb{E}[e^{t\varepsilon}]=e^{t^2/2}`$，
```math
S(\boldsymbol{a})=\frac{e^{c+d^2/2}}{e^{c+d^2}}=e^{-d^2/2}=e^{-\frac12\sigma^2\|\boldsymbol{q}\|^2}.
```
所以只要增大 $`\|\boldsymbol{q}\|`$ 或拉开各个 $`\boldsymbol{k}`$ 的方差，标准的二次型 Attention 就能把稀疏度压到任意接近 $`0`$。这给"让注意力更集中"提供了两个明确旋钮：增大 query 模长，或增大 key 的离散程度。

**GAU 的 $`\mathrm{relu}^2`$：只有负偏置才有机会稀疏。** 对 $`f=\mathrm{relu}^2`$，同样的高斯积分可以硬算出一个含 $`\mathrm{erf}`$ 的闭式解；定性结论是：只有当 $`\beta=\boldsymbol{q}\cdot\boldsymbol{\mu}\lt 0`$ 时，$`S(\boldsymbol{a})`$ 才有机会趋于 $`0`$。因为只有偏置为负，才有更多机会让 $`\mathrm{relu}`$ 输出 $`0`$，从而制造稀疏。这也说明 key 的 bias 项对 $`\mathrm{relu}^2`$ 型 GAU 可能是有益的。

**线性 Attention：存在正的下限。** 一般非负线性 Attention 为 $`a_j\propto\tilde{\boldsymbol{q}}^\top\tilde{\boldsymbol{k}}_j`$，其中 $`\tilde{\boldsymbol{q}}=g(\boldsymbol{q})`$、$`\tilde{\boldsymbol{k}}=h(\boldsymbol{k})`$。记 $`\tilde{\boldsymbol{k}}`$ 的均值与协方差为 $`\tilde{\boldsymbol{\mu}},\tilde{\Sigma}`$，则
```math
S(\boldsymbol{a})=\frac{\tilde{\boldsymbol{q}}^\top\tilde{\boldsymbol{\mu}}}{\sqrt{\tilde{\boldsymbol{q}}^\top(\tilde{\boldsymbol{\mu}}\tilde{\boldsymbol{\mu}}^\top+\tilde{\Sigma})\tilde{\boldsymbol{q}}}}=\frac{1}{\sqrt{1+\dfrac{\tilde{\boldsymbol{q}}^\top\tilde{\Sigma}\tilde{\boldsymbol{q}}}{(\tilde{\boldsymbol{q}}^\top\tilde{\boldsymbol{\mu}})^2}}}.
```
要让 $`S\to0`$，需要 $`\tilde{\boldsymbol{q}}^\top\tilde{\Sigma}\tilde{\boldsymbol{q}}\gg(\tilde{\boldsymbol{q}}^\top\tilde{\boldsymbol{\mu}})^2`$，即 $`\tilde{\boldsymbol{k}}`$ 序列的信噪比趋于 $`0`$。但 $`\tilde{\boldsymbol{k}}`$ 是非负向量，信噪比极低意味着几乎所有元素都差不多，序列能表达的信息非常有限——线性 Attention 因此只能表达"绝对位置的重要性"（比如某一列恒为 $`1`$），难以表达相对位置。若进一步假设 $`\tilde{\boldsymbol{k}}`$ 各分量独立同分布，$`\tilde{\boldsymbol{\mu}}=\tilde{\mu}\boldsymbol{1}`$、$`\tilde{\Sigma}=\tilde{\sigma}^2 I`$，则
```math
S(\boldsymbol{a})=\frac{1}{\sqrt{1+\left(\dfrac{\tilde{\sigma}}{\tilde{\mu}}\cdot\dfrac{\|\tilde{\boldsymbol{q}}\|_2}{\|\tilde{\boldsymbol{q}}\|_1}\right)^2}}.
```
$`\|\tilde{\boldsymbol{q}}\|_2/\|\tilde{\boldsymbol{q}}\|_1`$ 的上限是 $`\sqrt{d}`$，所以只有增大维度 $`d`$ 才能从根本上降低这个下限——这又回到了"低秩瓶颈"的结论，只是这次是从稀疏度而不是秩的角度得到的。

**显式 Decay 的线性 RNN：稀疏但不自适应。** 取 $`a=(\lambda^{n-1},\lambda^{n-2},\dots,\lambda,1)`$，$`\lambda\in(0,1]`$，则
```math
S(\boldsymbol{a})=\sqrt{\frac{(1-\lambda^n)(1+\lambda)}{n(1-\lambda)(1+\lambda^n)}},
```
当 $`\lambda\lt 1`$、$`n\to\infty`$ 时 $`S\to0`$。也就是说带 Decay 的线性 RNN 从来不缺稀疏性，它的问题是稀疏模式被固定成"随相对距离指数衰减"，无法根据内容自适应地关注远处的关键 token。

> **代码文件**：[ch07_05_attention_sparsity.py](../code/ch07_05_attention_sparsity.py)
> **环境要求**：需要安装依赖包：`pip install numpy matplotlib`

代码用蒙特卡洛与解析式对照：

- 标准 Attention 在 $`d=\sigma\|\boldsymbol{q}\|=2`$ 时实测 $`S=0.1432`$，解析值 $`e^{-2}=0.1353`$，两者在采样误差内一致；
- $`f=\mathrm{identity}`$ 的极简线性 Attention 最小稀疏度为 $`0.7978`$（在 $`\beta\approx-0.10`$ 处），始终存在较高下限；
- $`\mathrm{relu}^2`$ 在 $`\beta=-3`$ 时降到 $`0.0166`$，验证"只有负偏置才可能稀疏"；
- 非负线性 Attention 实测 $`S=0.9904`$，闭式解 $`0.9903`$，几乎完全重合；
- Decay RNN 在 $`\lambda=0.9`$、$`n=199`$ 时 $`S=0.3090`$，随 $`n`$ 继续下降，但稀疏模式是预先固定的。

![fig_07_05_attention_sparsity.png](../figures/fig_07_05_attention_sparsity.png)

**必然性**：稀疏度指标把"能否集中注意力"翻译成了一个只依赖权重分布的标量。二次型 Attention 的权重由 $`\boldsymbol{q}`$ 与 $`\boldsymbol{k}`$ 的内积直接决定，$`\|\boldsymbol{q}\|`$ 与 key 的方差都是连续可调的旋钮，因此稀疏度可以无下界地趋近 $`0`$；线性 Attention 把内积拆成两个特征向量的点积，归一化后分母多出一项由协方差贡献的"本底噪声"，稀疏度就被锁在一个正下限上。所谓"线性 Attention 能力稍逊"，本质是**它连'把注意力压到一个 token 上'这件最基础的事都做不到**。

### 5.14 前沿进展：Performer 是"Soft 版"的 Transformer-VQ

Transformer-VQ 用向量量化把 Key 压到一个小码本上，Attention 复杂度随序列长度线性化。苏剑林《我在Performer中发现了Transformer-VQ的踪迹》发现：**早期的 Performer 其实可以看成一个"软化"的 Transformer-VQ**，并据此给出了 Transformer-VQ 的一个新推导。

**回顾 Transformer-VQ。** 设 $`Q,K\in\mathbb{R}^{n\times d_k}`$、$`V\in\mathbb{R}^{n\times d_v}`$，把每个 $`\boldsymbol{k}_i`$ 替换为码本中最近的向量：
```math
K\approx\hat K\triangleq\Delta C,\qquad \Delta_{i,j}=\begin{cases}1,&j=\arg\min_{k=1,\dots,c}\|\boldsymbol{k}_i-\boldsymbol{c}_k\|\\0,&\text{otherwise}\end{cases}
```
其中 $`C\in\mathbb{R}^{c\times d_k}`$ 可训练，$`\Delta\in\{0,1\}^{n\times c}`$ 是 one-hot 分配矩阵。于是
```math
\exp(Q\hat K^\top)V=\exp(QC^\top\Delta^\top)V=\exp(QC^\top)(\Delta^\top V).
```
右端先算 $`\Delta^\top V`$（$`c\times d_v`$），再乘 $`\exp(QC^\top)`$（$`n\times c`$），复杂度对 $`n`$ 是线性的。

**Performer 的随机特征。** Performer 基于一个精确的期望恒等式：
```math
e^{\boldsymbol{q}\cdot\boldsymbol{k}}=\mathbb{E}_{\boldsymbol{\omega}\sim\mathcal{N}(\boldsymbol{0},I)}\left[e^{\boldsymbol{\omega}\cdot\boldsymbol{q}-\|\boldsymbol{q}\|^2/2}\,e^{\boldsymbol{\omega}\cdot\boldsymbol{k}-\|\boldsymbol{k}\|^2/2}\right].
```
用 $`m`$ 个采样点 $`\boldsymbol{\omega}_1,\dots,\boldsymbol{\omega}_m`$ 做蒙特卡洛，并丢掉不影响归一化结果的常数因子，就得到特征映射
```math
\tilde{\boldsymbol{q}}=\begin{pmatrix}e^{\boldsymbol{\omega}_1\cdot\boldsymbol{q}}\\\vdots\\e^{\boldsymbol{\omega}_m\cdot\boldsymbol{q}}\end{pmatrix},\qquad
\tilde{\boldsymbol{k}}=\begin{pmatrix}e^{-\|\boldsymbol{k}-\boldsymbol{\omega}_1\|^2/2}\\\vdots\\e^{-\|\boldsymbol{k}-\boldsymbol{\omega}_m\|^2/2}\end{pmatrix}.
```
对照 Transformer-VQ 的 $`\exp(QC^\top)`$ 与 $`\Delta`$，对应关系一目了然：$`\boldsymbol{\omega}_1,\dots,\boldsymbol{\omega}_m`$ 就是码本 $`C`$，$`\tilde{\boldsymbol{q}}`$ 就是 $`\exp(QC^\top)`$，而 $`\tilde{\boldsymbol{k}}`$ 的每一项是"$`\boldsymbol{k}`$ 到中心 $`\boldsymbol{\omega}_i`$ 的高斯相似度"，对它做 softmax 并令温度趋于 $`0`$，就退化为 one-hot 的 $`\Delta`$。所以 Performer 是**软分配**版本的 Transformer-VQ：码本随机采样且固定，分配是软的而非硬的。

**新推导：狄拉克函数 → GMM。** 利用 $`\delta`$ 函数的定义，
```math
e^{\boldsymbol{q}\cdot\boldsymbol{k}}=\int e^{\boldsymbol{q}\cdot\boldsymbol{\omega}}\,\delta(\boldsymbol{\omega}-\boldsymbol{k})\,d\boldsymbol{\omega}.
```
代入 Attention 的分子：
```math
\sum_j e^{\boldsymbol{q}\cdot\boldsymbol{k}_j}\boldsymbol{v}_j=\sum_j\boldsymbol{v}_j\int e^{\boldsymbol{q}\cdot\boldsymbol{\omega}}\delta(\boldsymbol{\omega}-\boldsymbol{k}_j)\,d\boldsymbol{\omega}=\int e^{\boldsymbol{q}\cdot\boldsymbol{\omega}}\left[\sum_j\delta(\boldsymbol{\omega}-\boldsymbol{k}_j)\boldsymbol{v}_j\right]d\boldsymbol{\omega}.
```
这正是"无限维线性 Attention"：积分号内的括号把每个 key 的位置变成一个测度。狄拉克函数相当于把训练集逐点背下来，没有泛化；用高斯混合模型近似条件分布
```math
p(\boldsymbol{\omega}\mid\boldsymbol{k}_j)\approx\sum_{y=1}^m\mathcal{N}(\boldsymbol{\omega};\boldsymbol{c}_y,\sigma^2 I)\,p(y\mid\boldsymbol{k}_j),
```
再令 $`\sigma\to0`$，就得到
```math
\sum_j e^{\boldsymbol{q}\cdot\boldsymbol{k}_j}\boldsymbol{v}_j\approx\sum_{y=1}^m e^{\boldsymbol{q}\cdot\boldsymbol{c}_y}\left[\sum_j p(y\mid\boldsymbol{k}_j)\boldsymbol{v}_j\right].
```
把 $`p(y\mid\boldsymbol{k}_j)`$ 取成 one-hot，就是 Transformer-VQ 的 $`\Delta`$；取成高斯 softmax，就是 Performer。这条推导把"量化"与"随机特征"统一成了同一个 GMM 近似的两个极限。

> **代码文件**：[ch07_05_performer_vq.py](../code/ch07_05_performer_vq.py)
> **环境要求**：需要安装依赖包：`pip install numpy matplotlib`

代码在 $`n=128`$、$`d=8`$ 的随机 Q/K/V 上对比精确 Attention、VQ 近似与 Performer 近似：

- VQ 的相对误差随码本增大单调下降：$`m=4`$ 时 $`0.7378`$、$`m=64`$ 时 $`0.4322`$，$`m=n=128`$ 时精确为 $`0`$（每个 key 自成一类）；
- Performer 随机特征误差从 $`0.8522`$ 降到 $`0.6942`$，收敛明显更慢——随机中心没有针对数据分布优化，这正是"$`\boldsymbol{\omega}`$ 固定、$`C`$ 可学"的差别；
- 软 VQ 在 $`\tau=0.05`$ 时与 hard VQ 的相对误差仅 $`7.2\times10^{-9}`$，归一化分配熵为 $`0`$；$`\tau=1`$ 时误差 $`0.20`$、熵 $`0.42`$，说明温度确实控制"硬/软"的过渡；
- 把 Performer 的 $`\tilde{\boldsymbol{k}}`$ 与以同一组中心做的高斯软分配比较，$`\tau=1`$ 时余弦相似度恰为 $`1.0000`$，从数值上确认了"Performer 的 key 特征就是 $`\tau=1`$ 的高斯软分配"。

![fig_07_05_performer_vq.png](../figures/fig_07_05_performer_vq.png)

**必然性**：标准 Attention 的 $`e^{\boldsymbol{q}\cdot\boldsymbol{k}}`$ 是一个"以每个 key 为中心的核密度"。要把它线性化，只有两条路：要么把连续的中心离散成有限码本（VQ），要么用随机特征去近似这个核的期望（Performer）。两者不是竞争关系，而是同一个 GMM 近似在"硬分配/软分配"两端的极限；理解了这一点，就能把 VQ 的码本、Performer 的随机中心、以及 GMM 的混合中心放在同一张图里看。
