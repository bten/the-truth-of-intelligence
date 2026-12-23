## 附录D：代码复现路径
### 从零实现 GPT-mini 的分步指南
以下是将本书各章知识综合起来，从零实现一个完整小型 GPT 模型的步骤顺序：

**第一步：数据准备**（第1章）

```python
# 目标：实现字符级或词级分词，构建训练数据集
# 关键函数：tokenize(), build_vocab(), create_dataset()
```

**第二步：词嵌入层**（第3-4章）

```python
# 目标：实现可学习的词嵌入矩阵
# class Embedding: __init__(vocab_size, d_model), forward(token_ids)
```

**第三步：位置编码**（第8章）

```python
# 目标：实现正弦位置编码或可学习位置嵌入
# class PositionalEncoding: sinusoidal_pe(max_len, d_model)
```

**第四步：多头注意力**（第5-7章）

```python
# 目标：实现完整的多头因果自注意力
# class MultiHeadAttention: __init__(h, d_model), forward(X)
# 关键：因果掩码（上三角为-inf）、缩放因子、QKV投影
```

**第五步：前馈网络**（第9章）

```python
# 目标：实现两层FFN（升维4倍+GELU+降维）
# class FeedForward: __init__(d_model, d_ff), forward(X)
```

**第六步：Transformer Block**（第10-11章）

```python
# 目标：组合 Pre-norm + MultiHeadAttention + 残差 + Pre-norm + FFN + 残差
# class TransformerBlock: __init__(...), forward(X)
```

**第七步：完整GPT**（第9-12章）

```python
# 目标：堆叠L个TransformerBlock，加上输出投影层
# class GPT: __init__(vocab_size, d_model, h, L, max_len), forward(token_ids)
```

**第八步：训练循环**（第12-14章）

```python
# 目标：实现完整训练循环（Adam优化器+Warmup+梯度裁剪）
# train(model, dataset, lr, warmup_steps, total_steps)
```

**第九步：文本生成**（第18章）

```python
# 目标：实现贪心、温度采样、Top-p采样三种解码策略
# generate(model, prompt, max_new_tokens, temperature, top_p)
```

**完整参考实现**

Andrej Karpathy 的 [nanoGPT](https://github.com/karpathy/nanoGPT) 是最接近本书思路的完整实现，代码简洁，注释详细，强烈推荐作为对照参考。
