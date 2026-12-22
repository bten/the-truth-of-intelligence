## 第19章　KV Cache与注意力的二次代价
### 19.4 数学
#### 定理19.1：自注意力 $`O(n^2)`$ 下界
全局注意力要求每个位置与所有 $`n`$ 个位置交互，注意力矩阵 $`A \in \mathbb{R}^{n \times n}`$ 需要 $`O(n^2 d)`$ 次操作和 $`O(n^2)`$ 存储。这是"全局交互"定义的直接推论，任何精确实现都需要至少 $`\Omega(n^2)`$ 操作。

> **结论的边界**：标准缩放点积注意力显式计算 $`QK^\top\in\mathbb R^{n\times n}`$，算术量与内存访问为 $`\Theta(n^2d)`$，这是**该实现**的代价。称作"下界"需额外复杂度假设：在 SETH 类假设与 $`d=\Omega(\log n)`$ 等条件下确有近似/精确注意力的二次时间下界结果；但线性注意力、稀疏/局部注意力、状态空间模型改变了**函数类或打分形式**，FlashAttention 等 IO 感知算法降低内存流量而不改算术阶。因此 $`O(n^2)`$ 是给定算法类的复杂度陈述，不是任意注意力机制的普适下界。

#### 定理19.2：KV Cache 的复杂度降低
|  | 计算（每步） | 生成 $`n`$ 词总计 |
| --- | --- | --- |
| 无 Cache | $`O(t^2 d)`$（重算所有历史） | $`O(n^3 d)`$ |
| 有 Cache | $`O(td)`$（只算新词） | $`O(n^2 d)`$ |


KV Cache 缓存历史 $`K, V`$，避免重复计算，将总生成计算量从 $`O(n^3 d)`$ 降为 $`O(n^2 d)`$，且不引入任何近似。

> **结论的边界**：KV Cache 把自回归解码中每步对历史 $`K,V`$ 的重算降为增量追加：总计算从 $`O(T^3d)`$ 级降到 $`O(T^2d)`$ 级、单步 $`O(Td)`$，代价是 $`O(T\,d\,L)`$ 级显存与带宽。该复杂度成立于**标准因果注意力、缓存不压缩、批量与序列长度给定**；MQA/GQA、KV 量化、滑动窗口与分页管理会改变常数与渐近，且实际吞吐常受内存带宽而非算术量限制。

#### 定理19.3：Flash Attention 的 IO 感知分析
|  | HBM 访问量 |
| --- | --- |
| 标准 Attention | $`O(n^2)`$（需将 $`A`$ 写入/读出 HBM） |
| Flash Attention | $`O(n^2 d/M)`$（$`M`$ = SRAM 大小，分块在 SRAM 内完成） |


Flash Attention 计算量不变，但通过分块（tiling）大幅减少 HBM 访问。在现代 GPU 上，HBM 带宽是瓶颈（而非 FLOP），因此 IO 减少直接转化为实际加速。

> **结论的边界**：FlashAttention 的 IO 复杂度 $`O(n^2d^2/M)`$（$`M`$ 为 SRAM 容量）是**给定分块算法与存储层级模型下的上界**，后续工作给出相应 IO 下界；它不改变 $`QK^\top`$ 的 $`\Theta(n^2d)`$ 算术量，也不改变输出（在不考虑数值误差时是精确注意力的重排）。因此"IO 感知分析"说明**内存流量**可优化，不能读作"打破 $`O(n^2)`$ 计算下界"；实际收益依赖硬件层级、$`d`$ 与序列长度。

### 19.5 代码
```python
import numpy as np
import time

def standard_attention(Q, K, V):
    """标准 Attention（需要 O(n²) 内存）"""
    n, d = Q.shape
    scores = Q @ K.T / np.sqrt(d)
    # Softmax
    scores -= scores.max(axis=-1, keepdims=True)
    A = np.exp(scores)
    A /= A.sum(axis=-1, keepdims=True)
    return A @ V

def attention_with_kv_cache(Q_new, K_cache, V_cache, K_new, V_new):
    """带 KV Cache 的增量注意力（只计算新词与历史的注意力）"""
    K_all = np.vstack([K_cache, K_new])
    V_all = np.vstack([V_cache, V_new])
    d = Q_new.shape[-1]
    scores = Q_new @ K_all.T / np.sqrt(d)
    scores -= scores.max(axis=-1, keepdims=True)
    A = np.exp(scores); A /= A.sum(axis=-1, keepdims=True)
    return A @ V_all, K_all, V_all

# 性能对比
np.random.seed(0)
d = 64
results = {}

for n in [64, 128, 256, 512]:
    Q = np.random.randn(n, d)
    K = np.random.randn(n, d)
    V = np.random.randn(n, d)
    t0 = time.time()
    for _ in range(10): standard_attention(Q, K, V)
    results[n] = (time.time() - t0) / 10

print("标准 Attention 时间随序列长度的增长：")
for n, t in results.items():
    print(f"  n={n:4d}: {t*1000:.2f} ms（理论比例 {n**2/64**2:.1f}x，实测比例 {t/results[64]:.1f}x）")
```

### 19.6 前沿进展：Kimi K3 的架构革命

**Kimi K3**（2026年发布）是全球首个开源的3T级模型（2.8万亿参数），其核心架构创新直接针对自注意力的 $`O(n^2)`$ 复杂度瓶颈，代表了长上下文效率优化的最新前沿。

**Kimi K3 架构总图**：

![fig_07_19_02.png](../figures/fig_07_19_02.png)

上图展示了 Kimi K3 的核心架构，包含 Kimi Delta Attention（KDA）和 Attention Residuals（AttnRes）两大创新组件，以及 Stable LatentMoE 稀疏专家网络结构。

#### 19.6.1 Kimi Delta Attention（KDA）——百万上下文不再"卡脖子"

**核心思想**：传统Transformer的自注意力具有二次方复杂度，当上下文扩展到100万token时，计算量爆炸。KDA是一种混合线性注意力机制，在注意力矩阵中引入"delta"（差分）结构，使模型在长序列上既能保持近似softmax注意力的表达力，又能享受线性注意力的效率红利。

##### 19.6.1.1 从线性注意力到Delta规则

**线性注意力作为在线学习**：线性注意力维护一个矩阵值的递归状态，累积键值关联：

```math
\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{k}_t \mathbf{v}_t^\top, \qquad \mathbf{o}_t = \mathbf{S}_t^\top \mathbf{q}_t
```

从快速权重的视角，$`\mathbf{S}_t`$ 作为关联记忆存储从键到值的瞬态映射。然而，这种方式无界累积状态，导致长上下文下的干扰问题。

**DeltaNet：在线梯度下降**：DeltaNet将递归更新重新解释为对重构损失的在线梯度下降：

```math
\mathcal{L}_t(\mathbf{S}) = \frac{1}{2}\|\mathbf{S}^\top \mathbf{k}_t - \mathbf{v}_t\|^2
```

以学习率 $`\beta_t`$ 进行梯度步长：

```math
\mathbf{S}_t = (\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top) \mathbf{S}_{t-1} + \beta_t \mathbf{k}_t \mathbf{v}_t^\top
```

这就是经典的**Delta规则**，将 $`\mathbf{S}`$ 视为可学习的关联记忆，不断向映射 $`\mathbf{k}_t \mapsto \mathbf{v}_t`$ 修正自身。

**Gated DeltaNet：权重衰减形式的遗忘**：Gated DeltaNet引入标量遗忘门 $`\alpha_t \in [0,1]`$：

```math
\mathbf{S}_t = \alpha_t (\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top) \mathbf{S}_{t-1} + \beta_t \mathbf{k}_t \mathbf{v}_t^\top
```

$`\alpha_t`$ 作为快速权重的**权重衰减**，实现了类似数据依赖的 $`L_2`$ 正则化的遗忘机制。

##### 19.6.1.2 KDA的递归更新公式

KDA对Gated DeltaNet的标量衰减进行了精细化，引入**细粒度对角门控** $`\mathrm{Diag}(\boldsymbol{\alpha}_t)`$，实现对记忆衰减和位置感知的细粒度控制：

```math
\mathbf{S}_t = \left(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top\right) \mathrm{Diag}(\boldsymbol{\alpha}_t) \mathbf{S}_{t-1} + \beta_t \mathbf{k}_t \mathbf{v}_t^\top
```

其中：
- $`\mathbf{S}_t \in \mathbb{R}^{d_k \times d_v}`$：矩阵形式的记忆状态
- $`\boldsymbol{\alpha}_t \in [0,1]^{d_k}`$：逐通道的衰减因子（细粒度门控）
- $`\beta_t \in [0,1]`$：学习率/更新强度
- $`\mathbf{o}_t = \mathbf{S}_t^\top \mathbf{q}_t`$：输出计算

##### 19.6.1.3 硬件高效的块式并行算法

KDA采用WY表示法将一系列rank-1更新压缩为紧凑表示：

```math
\mathbf{P}_{[t]}^r = \mathrm{Diag}(\boldsymbol{\gamma}_{[t]}^r) - \sum_{i=1}^r \mathrm{Diag}(\boldsymbol{\gamma}_{[t]}^{i \to r}) \mathbf{k}_{[t]}^i \mathbf{w}_{[t]}^{i\top}
```
```math
\mathbf{H}_{[t]}^r = \sum_{i=1}^r \mathrm{Diag}(\boldsymbol{\gamma}_{[t]}^{i \to r}) \mathbf{k}_{[t]}^i \mathbf{u}_{[t]}^{i\top}
```

其中累积衰减 $`\boldsymbol{\gamma}_{[t]}^{i \to r} := \prod_{k=i}^r \boldsymbol{\alpha}_{[t]}^k`$。

辅助向量 $`\mathbf{w}_t`$ 和 $`\mathbf{u}_t`$ 通过以下递归关系计算：

```math
\mathbf{w}_{[t]}^r = \beta_{[t]}^r \left( \mathrm{Diag}(\boldsymbol{\gamma}_{[t]}^r) \mathbf{k}_{[t]}^r - \sum_{i=1}^{r-1} \mathbf{w}_{[t]}^i \left( \mathbf{k}_{[t]}^{i\top} \mathrm{Diag}(\boldsymbol{\gamma}_{[t]}^{i \to r}) \mathbf{k}_{[t]}^r \right) \right)
```
```math
\mathbf{u}_{[t]}^r = \beta_{[t]}^r \left( \mathbf{v}_{[t]}^r - \sum_{i=1}^{r-1} \mathbf{u}_{[t]}^i \left( \mathbf{k}_{[t]}^{i\top} \mathrm{Diag}(\boldsymbol{\gamma}_{[t]}^{i \to r}) \mathbf{k}_{[t]}^r \right) \right)
```

应用UT变换减少非matmul FLOPs：

```math
\mathbf{M}_{[t]} = \left( \mathbf{I} + \mathrm{StrictTril}\left( \mathrm{Diag}(\beta_{[t]}) (\boldsymbol{\Gamma}_{[t]}^{1 \to C} \odot \mathbf{K}_{[t]}) \left( \frac{\mathbf{K}_{[t]}}{\boldsymbol{\Gamma}_{[t]}^{1 \to C}} \right)^\top \right) \right)^{-1} \mathrm{Diag}(\beta_{[t]})
```

输出计算采用块间递归、块内并行策略：

```math
\mathbf{O}_{[t]} = \underbrace{(\boldsymbol{\Gamma}_{[t]}^{1 \to C} \odot \mathbf{Q}_{[t]}) \mathbf{S}_{[t]}}_{\text{块间}} + \underbrace{\mathrm{Tril}\left( (\boldsymbol{\Gamma}_{[t]}^{1 \to C} \odot \mathbf{Q}_{[t]}) \left( \frac{\mathbf{K}_{[t]}}{\boldsymbol{\Gamma}_{[t]}^{1 \to C}} \right)^\top \right) (\mathbf{U}_{[t]} - \mathbf{W}_{[t]} \mathbf{S}_{[t]})}_{\text{块内}}
```

##### 19.6.1.4 效率分析与DPLR对比

KDA与广义DPLR（Diagonal-Plus-Low-Rank）公式在表达能力上一致，但KDA通过将变量 $`\mathbf{a}`$ 和 $`\mathbf{b}`$ 都绑定到 $`\mathbf{k}`$，有效地缓解了数值精度瓶颈：
- 将二级块矩阵计算从4个减少到2个
- 进一步消除了3个额外的矩阵乘法
- 算子效率相比DPLR公式提升约**100%**

##### 19.6.1.5 KDA的神经参数化

对于每个注意力头 $`h`$，KDA的输入计算如下：

```math
\mathbf{q}_t^h, \mathbf{k}_t^h = \mathrm{L2Norm}(\mathrm{Swish}(\mathrm{ShortConv}(\mathbf{W}_{q/k}^h \mathbf{x}_t))) \in \mathbb{R}^{d_k}
```
```math
\mathbf{v}_t^h = \mathrm{Swish}(\mathrm{ShortConv}(\mathbf{W}_v^h \mathbf{x}_t)) \in \mathbb{R}^{d_v}
```
```math
\boldsymbol{\alpha}_t^h = f(\mathbf{W}_\alpha^\uparrow \mathbf{W}_\alpha^\downarrow \mathbf{x}_t) \in [0,1]^{d_k}
```
```math
\beta_t^h = \mathrm{Sigmoid}(\mathbf{W}_\beta^h \mathbf{x}_t) \in [0,1]
```

其中 $`\mathbf{q}`$ 和 $`\mathbf{k}`$ 的L2归一化确保特征值稳定性，细粒度衰减 $`\boldsymbol{\alpha}_t`$ 通过低秩投影参数化。

**关键数学性质**：
- **表达力保持**：通过细粒度对角门控，KDA能够在保持线性注意力效率的同时，实现近似softmax注意力的表达力
- **效率突破**：在百万token上下文中，解码速度提升至原来的**6.3倍**，KV缓存使用减少高达**75%**
- **位置感知**：细粒度门控机制天然实现了位置感知和最近性偏置，无需额外的位置编码
- **工程贡献**：Kimi团队向vLLM社区贡献了KDA的prefix caching实现

#### 19.6.2 Attention Residuals（AttnRes）——用不到2%的代价换来25%的效率

**核心思想**：如果说KDA解决了"横向"（序列长度）的瓶颈，那么AttnRes解决的是"纵向"（模型深度）的问题。传统残差连接无差别地将每一层的输出传递给后续层，而AttnRes选择性检索跨深度的表征——不是每一层的信息都值得被均匀累积。

**关键数学性质**：
- **选择性传递**：以不到**2%**的额外计算成本，换来了约**25%**的训练效率提升
- **自优化能力**：K3在15小时自主迭代中，将AttnRes kernel的前向+反向传播时间从283.6ms压至114.4ms

#### 19.6.3 MoE架构的极致：896个专家，每次只激活16个

K3采用Stable LatentMoE架构，896位专家中每次只激活16位，稀疏度高达约1:56。关键技术包括：
- **Quantile Balancing**：从路由器分数的分位数推导专家分配，消除传统MoE训练中敏感的平衡超参数
- **Per-Head Muon**：将Muon优化器扩展到逐头独立优化，实现更自适应的学习

#### 19.6.4 代码验证：KDA递归更新与Delta规则实现

> **代码文件**：[ch19_kda_attnres.py](../code/ch19_kda_attnres.py)

![fig_07_19_01.png](../figures/fig_07_19_01.png)

##### 19.6.4.1 Delta规则的在线学习视角

以下代码实现了KDA的核心递归更新公式，验证了Delta规则作为在线梯度下降的数学本质：

```python
import numpy as np

def delta_rule_update(S_prev, k_t, v_t, beta_t, alpha_t):
    """
    KDA递归更新：Delta规则的在线梯度下降实现
    S_t = (I - beta_t * k_t @ k_t.T) @ Diag(alpha_t) @ S_prev + beta_t * k_t @ v_t.T
    """
    d_k, d_v = S_prev.shape
    I = np.eye(d_k)
    # 计算 Delta 规则更新
    S_t = (I - beta_t * np.outer(k_t, k_t)) @ np.diag(alpha_t) @ S_prev + beta_t * np.outer(k_t, v_t)
    return S_t

def kda_recurrent(Q, K, V, alpha, beta):
    """
    KDA完整递归计算：逐token更新记忆状态
    """
    n, d_k = Q.shape
    d_v = V.shape[1]
    S = np.zeros((d_k, d_v))
    outputs = []
    
    for t in range(n):
        S = delta_rule_update(S, K[t], V[t], beta[t], alpha[t])
        o_t = S.T @ Q[t]
        outputs.append(o_t)
    
    return np.array(outputs)
```

##### 19.6.4.2 细粒度门控与位置感知

KDA的细粒度对角门控 $`\boldsymbol{\alpha}_t \in [0,1]^{d_k}`$ 实现了逐通道的衰减控制，这是KDA相比Gated DeltaNet的关键改进：

```python
def compute_fine_grained_gate(x, W_alpha_down, W_alpha_up):
    """
    计算细粒度衰减门控：alpha_t = f(W_alpha_up @ W_alpha_down @ x)
    通过低秩投影实现参数高效的逐通道门控
    """
    return sigmoid(W_alpha_up @ W_alpha_down @ x)

def compute_learning_rate(x, W_beta):
    """
    计算学习率：beta_t = sigmoid(W_beta @ x)
    """
    return sigmoid(W_beta @ x)
```

##### 19.6.4.3 效率对比实验

通过对比标准注意力、线性注意力和KDA的计算复杂度，验证KDA在保持表达力的同时实现的效率提升：

```python
def standard_attention(Q, K, V):
    """标准注意力 O(n²)"""
    n, d = Q.shape
    scores = Q @ K.T / np.sqrt(d)
    scores -= scores.max(axis=-1, keepdims=True)
    A = np.exp(scores)
    A /= A.sum(axis=-1, keepdims=True)
    return A @ V

def linear_attention(Q, K, V):
    """线性注意力 O(n)"""
    n, d = Q.shape
    KV = K.T @ V
    Z = 1 / (Q @ K.sum(axis=0) + 1e-6)
    return (Q @ KV) * Z[:, None]
```

##### 19.6.4.4 实验结论

KDA+AttnRes的组合构成了一个"横纵双修"的效率架构：

1. **KDA解决横向（序列长度）瓶颈**：通过细粒度对角门控和Delta规则，在保持线性时间复杂度的同时，实现了近似softmax注意力的表达力和位置感知能力

2. **AttnRes解决纵向（模型深度）瓶颈**：通过选择性跨深度表征传递，以不到2%的额外计算成本换取25%的训练效率提升

3. **混合架构策略**：Kimi Linear采用3:1的KDA/MLA混合比例，在纯线性注意力的效率和全局注意力的表达力之间取得最佳平衡

这种系统性架构重设计解释了为什么K3能在参数量暴增至2.8万亿的同时，仍然保持可控的训练和推理成本。这不是简单的"堆参数"，而是算法创新驱动的效率革命。

---
