## 附录C：论文精读路径
以下按章节顺序列出最重要的原始论文，建议在完成对应章节的学习后阅读。

### 第一部分：语言
+ Shannon, C.E. (1948). _A Mathematical Theory of Communication_. Bell System Technical Journal.（信息论的奠基论文）
+ Bengio, Y. et al. (2003). _A Neural Probabilistic Language Model_. JMLR.（神经网络语言模型的早期工作）

### 第二部分：词
+ Mikolov, T. et al. (2013). _Distributed Representations of Words and Phrases and their Compositionality_. NeurIPS.（Word2Vec）
+ Pennington, J. et al. (2014). _GloVe: Global Vectors for Word Representation_. EMNLP.（GloVe词向量）

### 第三部分：注意力
+ Bahdanau, D. et al. (2015). _Neural Machine Translation by Jointly Learning to Align and Translate_. ICLR.（注意力机制的提出）
+ Vaswani, A. et al. (2017). _Attention Is All You Need_. NeurIPS.（Transformer架构）
+ Jain, S. & Wallace, B.C. (2019). _Attention is not Explanation_. NAACL.（注意力可解释性的质疑）

### 第四部分：位置
+ Su, J. et al. (2021). _RoFormer: Enhanced Transformer with Rotary Position Embedding_.（RoPE）
+ Press, O. et al. (2021). _Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation_.（ALiBi）
+ Peng, B. et al. (2023). _YaRN: Efficient Context Window Extension of Large Language Models_.（YaRN长上下文扩展）

### 第五部分：网络
+ He, K. et al. (2016). _Deep Residual Learning for Image Recognition_. CVPR.（残差连接）
+ Ba, J.L. et al. (2016). _Layer Normalization_.（LayerNorm）
+ Hendrycks, D. & Gimpel, K. (2016). _Gaussian Error Linear Units (GELUs)_.（GELU激活函数）
+ Dai, D. et al. (2022). _Knowledge Neurons in Pretrained Transformers_.（知识神经元假说）

### 第六部分：训练
+ Rumelhart, D.E. et al. (1986). _Learning Representations by Back-propagating Errors_. Nature.（反向传播算法）
+ Kingma, D.P. & Ba, J. (2015). _Adam: A Method for Stochastic Optimization_. ICLR.（Adam优化器）
+ Loshchilov, I. & Hutter, F. (2019). _Decoupled Weight Decay Regularization_. ICLR.（AdamW）
+ Srivastava, N. et al. (2014). _Dropout: A Simple Way to Prevent Neural Networks from Overfitting_. JMLR.（Dropout）
+ Belkin, M. et al. (2019). _Reconciling Modern Machine-Learning Practice and the Classical Bias-Variance Trade-off_. PNAS.（双重下降）

### 第七部分：规模
+ Radford, A. et al. (2018). _Improving Language Understanding by Generative Pre-Training_.（GPT-1，CLM预训练）
+ Kaplan, J. et al. (2020). _Scaling Laws for Neural Language Models_.（Scaling Law的经典论文）
+ Hoffmann, J. et al. (2022). _Training Compute-Optimal Large Language Models_.（Chinchilla，最优计算分配）

### 第八部分：对齐
+ Ouyang, L. et al. (2022). _Training Language Models to Follow Instructions with Human Feedback_.（InstructGPT，RLHF）
+ Rafailov, R. et al. (2023). _Direct Preference Optimization: Your Language Model is Secretly a Reward Model_.（DPO）
+ Bai, Y. et al. (2022). _Constitutional AI: Harmlessness from AI Feedback_.（Constitutional AI）

### 第九部分：推理与效率
+ Dao, T. et al. (2022). _FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness_.（FlashAttention）
+ Hu, E.J. et al. (2022). _LoRA: Low-Rank Adaptation of Large Language Models_. ICLR.（LoRA）
+ Leviathan, Y. et al. (2023). _Fast Inference from Transformers via Speculative Decoding_.（推测解码）
+ Ainslie, J. et al. (2023). _GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints_.（分组查询注意力）
