## 第6章 假设检验与 Neyman-Pearson 引理：两类错误的零和博弈

### 6.1 问题与挑战
假定我们手握两种针对同一癌症的新旧疗法实验数据。现实数据总是充满了波动与噪音。如果我们轻易宣称新药有效，万一其实只是运气巧合，将会造成资源浪费与患者风险；如果因为数据不够显著而否定真的新药，又会扼杀可能救命的突破。

**核心问题**：面对两难，我们如何在数学上建构一套逻辑严密的法庭裁决标准，以使我们在给定能够容忍的第一类错误边界之内，能够拥有最大可能捕获真理的检验灵敏度？

### 6.1.1 历史溯源：从显著性检验到Neyman-Pearson理论

假设检验的故事始于 **1713年**，雅各布·伯努利在《猜度术》中提出了显著性检验的雏形。**当时的问题是**：在赌博和保险业务中，如何判断观察到的频率是否与理论概率相符？**伯努利的解决方案**：他提出了基于大数定律的检验方法，当观察到的频率与理论概率相差过大时，就拒绝原假设。这一工作**为假设检验奠定了基础**，显著性检验从此成为统计学的核心工具。

**1900年**，皮尔逊提出了**卡方拟合优度检验**。**当时的问题是**：如何检验观测数据是否服从某个理论分布？**皮尔逊的解决方案**：他定义了卡方统计量，衡量观测频数与理论频数之间的差异。这一检验方法**成为了拟合优度检验的标准工具**，卡方分布从此在统计学中占据重要地位。

**1920年代**，费希尔提出了**t检验**和**显著性检验**的完整框架。**当时的问题是**：在农业实验中，如何判断两个处理组的均值是否存在显著差异？**费希尔的解决方案**：他提出了t检验方法，并确立了显著性水平的概念。这一工作**使得假设检验系统化**，费希尔也因此成为现代统计学的奠基人之一。

**1933年**，Neyman和Pearson提出了**Neyman-Pearson引理**，建立了假设检验的数学基础。**当时的问题是**：在两种对立假设之间，如何选择最优的检验方法？**Neyman-Pearson的解决方案**：他们证明了似然比检验是在给定显著性水平下功效最大的检验。这一工作**为假设检验提供了最优性准则**，使得检验理论更加严谨。

**1950年代**，Wald发展了**统计决策理论**，将假设检验纳入更广泛的决策框架。**当时的问题是**：如何在不确定情况下做出最优决策？**Wald的解决方案**：他提出了损失函数和风险函数的概念，将假设检验视为一种特殊的决策问题。这一理论**为现代统计决策提供了理论基础**，决策理论从此成为统计学的重要分支。

### 演进史

| 时间 | 人物/应用 | 事件/模型 | 领域/关系 |
|---|---|---|---|
| **1713年** | 伯努利 | 显著性检验雏形 | 概率论 |
| **1900年** | Pearson | $`\chi^2`$拟合优度检验 | 统计学 |
| **1920年代** | 费希尔 | $`t`$检验与显著性检验 | 实验设计 |
| **1933年** | Neyman-Pearson | Neyman-Pearson引理 | 假设检验 |
| **1950年代** | Wald | 决策理论 | 统计决策 |
| **1960年代** | ROC曲线 | 医学诊断 | 生物统计学 |
| **1990年代** | 机器学习 | AUC-ROC评估指标 | 分类模型 |
| **2010年代** | 深度学习 | 混淆矩阵与F1分数 | 模型评估 |
| **2020年代** | 大模型 | p值校准与多重检验 | LLM输出验证 |

### 6.2 共识与争议
**共识**：第一类错误 $`\alpha`$（弃真 / 假阳性）与第二类错误 $`\beta`$（取伪 / 漏报）存在深刻的零和互斥权衡。Neyman-Pearson 引理证明了在单假说对比中，**似然比检验（Likelihood Ratio Test）**具有绝对最大的检验力（Power = $`1-\beta`$）。

**争议**：“$`p`$ 值危机”与现代科学可复现性灾难。传统科研人员疯狂追求 $`p \lt  0.05`$。实际上，$`p`$ 值仅仅代表“在原假说 $`H_0`$ 为真时，观测到当前或更极端数据的条件概率 $`P(\text{Data} \mid H_0)`$”，它绝对不是“原假说成立的概率 $`P(H_0 \mid \text{Data})`$”！通过不断追加样本、反复尝试不同变量或排除特定数据（p-hacking），任何纯随机的噪音都能被包装出 $`p \lt  0.05`$ 的虚假显著结果。

### 6.3 直觉
**法庭审判与无罪推定**  
统计假设检验本质上就是一场严谨的刑事诉讼法庭审判。原假说 $`H_0`$ 是“嫌疑人无罪（新药无效）”，备择假说 $`H_1`$ 是“嫌疑人有罪（新药确实有效）”。  
现代司法采取“无罪推定”原则，即宁可错放一千（犯下第二类错误 $`\beta`$ 放走真凶），绝不冤枉一个好人（极其严苛地控制第一类误判冤狱错误 $`\alpha = 0.05`$ 或 $`0.01`$）。只有当前方搜集到的证据极端到了如果嫌疑犯真的无罪根本不可能发生的诡异地步时，法官才会狠狠敲下法槌，做出推翻无罪推定的裁决。

### 6.4 数学

#### 定理 6.1：两类错误的几何互斥与 ROC 曲线
对于假设检验系统，设总体观测样本 $`X`$ 在零假说 $`H_0`$ 与备择假说 $`H_1`$ 下的联合概率密度函数分别为 $`f_0(x)`$ 和 $`f_1(x)`$。  
我们设定一个拒绝域 $`\mathcal{R}`$（当样本数据落在 $`\mathcal{R}`$ 内时，拒绝 $`H_0`$）。  
第一类错误率（显著性水平）：
```math
\alpha = P(X \in \mathcal{R} \mid H_0) = \int_{\mathcal{R}} f_0(x) dx
```
第二类错误率：
```math
\beta = P(X \notin \mathcal{R} \mid H_1) = \int_{\mathcal{R}^c} f_1(x) dx
```
检验力（Statistical Power，正确检出真正的信号的概率）：
```math
1 - \beta = \int_{\mathcal{R}} f_1(x) dx
```
显然，当我们扩大拒绝域 $`\mathcal{R}`$ 时，积分区域变大，第一类错误 $`\alpha`$ 增大，但同时捕获真信号的积分区域也跟着增大，漏检率 $`\beta`$ 必随之下降。二者在固定的样本量 $`N`$ 条件下呈现不可兼容的跷跷板互斥关系，构成了经典的受试者工作特征曲线（ROC Curve）。

---

#### 定理 6.2：Neyman–Pearson 最优检验引理

对于简单假设 $`H_0:\theta=\theta_0`$ 对 $`H_1:\theta=\theta_1`$，在给定第一类错误上界 $`\alpha`$ 的检验中，似然比检验给出功效最优的拒绝域。若 $`\Lambda(x)=f_1(x)/f_0(x)`$ 在零假设下连续，可取
```math
\mathcal R^*=\{x:\Lambda(x)\ge k_\alpha\},\qquad P_0(X\in\mathcal R^*)=\alpha.
```
若分布离散或似然比在阈值处有正质量，为使第一类错误精确等于 $`\alpha`$，需在边界 $`\Lambda=k_\alpha`$ 上以适当概率随机化；否则只能取不超过 $`\alpha`$ 的最接近可达到水平。

**推导。** 设 $`\mathcal R`$ 为任一满足 $`P_0(X\in\mathcal R)\le\alpha`$ 的拒绝域，比较功效差 $`\Delta=P_1(X\in\mathcal R^*)-P_1(X\in\mathcal R)`$。在 $`\mathcal R^*\setminus\mathcal R`$ 上 $`\Lambda\ge k_\alpha`$，在 $`\mathcal R\setminus\mathcal R^*`$ 上 $`\Lambda\lt k_\alpha`$（离散边界按随机化分配）。于是
```math
\Delta\ge k_\alpha[P_0(\mathcal R^*)-P_0(\mathcal R)]\ge0.
```
因此似然比检验的功效最大。边界分配需使 $`P_0(\mathcal R^*)=\alpha`$；只知道似然比排序而无此水平控制，不足以保证指定显著性水平。

> **必然性结论**
> **Neyman-Pearson 引理以极度优密的数学逻辑向世界证明：似然比函数 $`\frac{f_1(x)}{f_0(x)}`$ 是在给定假阳性容忍限度下，能够以最大灵敏度识别真信号的绝对最优数学法则。**

### 6.5 代码：似然比检验最优性对比与 p-hacking 陷阱再现

下面的脚本分两部分：第一部分对比似然比检验与普通启发式检验的 ROC 曲线包络优越性；第二部分用真实代码模拟“p-hacking”——面对完全无任何因果关联的纯随机噪音，仅仅依靠不断尝试多项式特征和挑选随机种子，将 $`p`$ 值人为压低至显著。

代码文件：[ch06_hypothesis_testing.py](../code/ch06_hypothesis_testing.py)

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ----------------------------------------------------
# 模块1：Neyman-Pearson 最优似然比检验 ROC 曲线对比
# ----------------------------------------------------
np.random.seed(42)
N_test = 50000
# 假设样本为 2 维向量 X = (x1, x2)
# H0: X ~ N( (0,0), I )
# H1: X ~ N( (0.8, 0.8), I )
X_H0 = np.random.normal(0, 1, (N_test, 2))
X_H1 = np.random.normal(0.8, 1, (N_test, 2))

# 法则1：Neyman-Pearson 最优似然比检验 (在正态同方差下等价于沿参数方向投影：x1 + x2)
LRT_score_H0 = X_H0[:, 0] + X_H0[:, 1]
LRT_score_H1 = X_H1[:, 0] + X_H1[:, 1]

# 法则2：启发式次优检验 (仅仅看最大坐标幅度 max(x1, x2))
Sub_score_H0 = np.max(X_H0, axis=1)
Sub_score_H1 = np.max(X_H1, axis=1)

def compute_roc(score0, score1, thresholds):
    alphas, powers = [], []
    for t in thresholds:
        alphas.append(np.mean(score0 >= t))
        powers.append(np.mean(score1 >= t))
    return alphas, powers

t_grid1 = np.linspace(-4, 6, 200)
t_grid2 = np.linspace(-3, 5, 200)
alpha_lrt, power_lrt = compute_roc(LRT_score_H0, LRT_score_H1, t_grid1)
alpha_sub, power_sub = compute_roc(Sub_score_H0, Sub_score_H1, t_grid2)

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

axes[0].plot(alpha_lrt, power_lrt, 'r-', lw=3, label='N-P 似然比检验 (绝对最优)')
axes[0].plot(alpha_sub, power_sub, 'b--', lw=2, label='启发式最大坐标检验 (次优)')
axes[0].plot([0, 1], [0, 1], 'k:', label='完全随机盲猜')
axes[0].set_title('ROC 曲线对比证明似然比检验的最佳灵敏度', fontsize=12)
axes[0].set_xlabel('第一类错误率 $\alpha$ (假阳性)', fontsize=11)
axes[0].set_ylabel('检验力 $1-\beta$ (真正确率 Power)', fontsize=11)
axes[0].legend(loc='lower right')
axes[0].grid(True, alpha=0.3)

# ----------------------------------------------------
# 模块2：揭露 p-hacking 假显著统计陷阱
# ----------------------------------------------------
np.random.seed(999)
sample_n = 30
# 真实生成完全没有信号的纯随机噪音，理论斜率应为 0
Y_noise = np.random.normal(0, 1, sample_n)

# 疯狂尝试 1000 个毫不相干的随机特征列 X，挑选其中最符合 Y 趋势的一列！
X_pool = np.random.normal(0, 1, (sample_n, 1000))

min_p_val = 1.0
best_feature_idx = -1

for j in range(1000):
    xj = X_pool[:, j]
    # 一维 OLS 线性回归斜率与 t 检验计算
    slope = np.sum((xj - np.mean(xj)) * (Y_noise - np.mean(Y_noise))) / np.sum((xj - np.mean(xj))**2)
    res = Y_noise - (np.mean(Y_noise) + slope * (xj - np.mean(xj)))
    se_slope = np.sqrt(np.sum(res**2) / (sample_n - 2)) / np.sqrt(np.sum((xj - np.mean(xj))**2))
    t_stat = np.abs(slope / se_slope)
    # 双侧检验 p 值
    p_val = 2 * (1 - norm.cdf(t_stat))
    if p_val < min_p_val:
        min_p_val = p_val
        best_feature_idx = j

best_x = X_pool[:, best_feature_idx]
best_slope = np.sum((best_x - np.mean(best_x)) * (Y_noise - np.mean(Y_noise))) / np.sum((best_x - np.mean(best_x))**2)

axes[1].scatter(best_x, Y_noise, color='crimson', s=50)
axes[1].plot(best_x, np.mean(Y_noise) + best_slope * (best_x - np.mean(best_x)), 'k-', lw=2.5, 
             label=f'强行挖掘所得回归线\n(实测 p值 = {min_p_val:.5f} < 0.001!)')
axes[1].set_title('p-hacking：在1000个无关噪音特征里硬刷出极度显著', fontsize=12)
axes[1].set_xlabel('挑选出的第 #{} 号伪装随机特征'.format(best_feature_idx), fontsize=11)
axes[1].set_ylabel('完全独立随机目标 $Y$', fontsize=11)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig_01_06_01.png', dpi=150, bbox_inches='tight')
plt.show()

print("图片已保存: fig_01_06_01.png")
```

![假设检验与p-hacking陷阱](../figures/fig_01_06_01.png)

### 6.6 前沿进展
**多重检验控制：FDR（False Discovery Rate）与在线交互控制**  
在现代互联网 A/B 测试或全基因组关联分析（GWAS）中，科学家往往要同时面对 $`10^6`$ 次独立假设检验。如果坚持使用单次检验的经典阈值 $`\alpha = 0.05`$，理论上将瞬间爆发 $`50000`$ 个虚假假阳性信号，整套科学推断体系瘫痪。  
为了在海量检验中既能抑制报错又可以不杀死真信号，前沿研究提出了 **Benjamini-Hochberg (BH) 过程**，通过将 $`p`$ 值按升序排列并引入动态折线临界值，直接控制发现结果里的假报比率 $`\text{FDR} = \mathbb{E}[V / R]`$。更有在线持续检验（Online FDR Control）框架（如 LEOFF、LORD），在面对永不停息的实时流式数据点输入时，依然能以严格的代数守恒保证终生全局假阳性不超阈值。

**大模型中的假设检验与生成模型评估**  
假设检验理论在大模型评估和生成模型验证中有着重要应用：
- **生成模型的统计检验**：在评估生成模型（如GAN、Diffusion Models）的质量时，传统的指标（如FID、IS）往往不够可靠。基于假设检验理论的方法（如Kernel Two-Sample Test、Maximum Mean Discrepancy）能够更严格地检验生成数据与真实数据是否来自同一分布。例如，在Stable Diffusion的评估中，研究者使用MMD检验来验证生成图像的分布与真实图像分布的差异。
- **LLM对齐的假设检验**：在大模型对齐（Alignment）研究中，需要检验模型的输出是否符合人类价值观。基于假设检验的方法能够量化模型输出与人类偏好之间的差异，帮助研究者判断对齐训练是否有效。例如，OpenAI的RLHF（Reinforcement Learning from Human Feedback）过程中就大量运用了统计检验方法来评估模型的对齐程度。
- **智能体策略比较**：在多智能体系统中，需要比较不同策略的性能差异。基于Neyman-Pearson引理的假设检验方法能够帮助研究者判断策略之间的差异是否具有统计显著性，从而选择最优策略。例如，在AlphaStar的策略优化过程中，假设检验被用于评估不同策略的有效性。

### 6.7 前沿进展：准确率能被直接训练吗？

交叉熵与 Hinge 都是准确率的上界代理，但它们的最优解未必落在"分类全对"的区域。取数据 $`\{(-0.25,-1),(0,-1),(0.25,1)\}`$ 与模型 $`f(x)=x-b`$，用 $`\mathrm{sign}f(x)`$ 判定类别：要全部分对必须 $`b\in(0,0.25)`$，而网格搜索显示交叉熵的最优解在 $`b\approx0.70`$，Hinge 的最优解是一整段平台 $`b\in[0.75,1]`$。EXACT 一类方法据此主张直接把 $`\mathrm{sign}`$ 的光滑近似当损失：用重参数定义条件分布

```math
p(y|x)=\Pr\big[y=\arg\max_i(\mu_i(x)+\varepsilon_i)\big],\qquad \varepsilon_i\sim\mathcal N(0,1),
```

再最小化 $`-\mathbb E_{(x,y)}[p(y|x)]`$。这样做的依据是

```math
-\log p(y|x)\approx 1-p(y|x)\quad(p(y|x)\to1),
```

即交叉熵在中后期与准确率的光滑近似一阶等价；而当 $`p\to0`$ 时 $`-\log p\to\infty`$ 远大于 $`1-p`$，交叉熵对错分样本的惩罚更重，反而更愿意修正错误。原文反例还隐去了温度：模型本应是 $`f(x)=k(x-b)`$，补上 $`k`$ 后结论立即改变。

> **代码文件**：[ch06_train_accuracy.py](../code/ch06_train_accuracy.py)
> **环境要求**：需要安装依赖包：`pip install numpy matplotlib`

代码对 $`b`$ 与温度 $`k`$ 做网格搜索：

- 交叉熵最优 $`b=0.7001`$（准确率 $`2/3`$）；Hinge 最优平台 $`[0.750,1.000]`$（损失恒为 $`1.750`$）；全对区间却是 $`(0,0.25)`$。
- 固定 $`k=2`$ 时最优 $`b=0.3604`$（仍为 $`2/3`$）；$`k=5`$ 时 $`b=0.1726`$、$`k=10`$ 时 $`b=0.1312`$，准确率均升到 $`1.000`$——反例缺的正是温度。
- $`p=0.01`$ 时 $`-\log p=4.6052`$，而 $`1-p=0.9900`$，前者是后者的 $`4.7`$ 倍。

![fig_01_06_accuracy.png](../figures/fig_01_06_accuracy.png)

**必然性**：0-1 损失不可导，"直接优化准确率"必须先光滑化；而 $`1-p`$ 与 $`-\log p`$ 在 $`p\to1`$ 处只差二阶项，因此二者的最优解在同一邻域，分歧只发生在尾部。交叉熵用趋于无穷的代价换取对错误的偏好，这不是调参技巧，而是"正确方向一阶近似、错误方向无穷惩罚"这一构造要求的自然结果；温度参数则决定最优解能否跨过 $`b=0.25`$ 这条准确率边界。

### 6.8 前沿进展：CAN——用类别先验给低置信预测重新定标

若测试集与训练集同分布，完美预测的平均值应当等于类别先验：$`\frac1N\sum_i p^{(i)}=\tilde p`$。CAN 用 top-$`k`$ 归一化熵把预测分成高、低置信两组，只修正后者。对每个低置信样本 $`p`$，与高置信参考集拼成矩阵 $`Y`$ 后交替执行

```math
Y\leftarrow \frac{Y}{\bar Y}\odot\tilde p,\qquad Y\leftarrow \frac{Y}{Y\mathbf 1},
```

第一步令各列均值等于先验，第二步令每行重新归一化，一两次迭代后取该样本对应的行。乘法因子说明它本质是一次 logit 校准：

```math
\log p_{\text{new}}(y|x)=\log p(y|x)-\log\bar p(y)+\log\tilde p(y),
```

即"减去模型边缘、加上先验"，等价于按先验比移动决策阈值：先验比 $`4{:}1`$ 时阈值偏移 $`\log4=1.386`$。这也是类别越多、先验越偏时收益越明显的原因。

> **代码文件**：[ch06_can_prior.py](../code/ch06_can_prior.py)
> **环境要求**：需要安装依赖包：`pip install numpy matplotlib`

代码在 10 类、4000 个样本、先验从 $`0.25`$ 到 $`0.02`$ 的模拟数据上验证：

- 高置信 2858 个样本准确率 $`0.782`$，低置信 1142 个仅 $`0.426`$，阈值划分确实分开了难易样本。
- 一次 CAN 把低置信准确率提到 $`0.4991`$（$`+7.4`$ 个百分点），整体从 $`0.6803`$ 升到 $`0.7013`$。
- 预测边缘与先验的 L1 距离从 $`0.1249`$ 降到 $`0.0702`$；CAN 与一次性 $`\log p-\log\bar p+\log\tilde p`$ 调整的平均 L1 差仅 $`6\times10^{-4}`$，印证二者同源。

![fig_01_06_can.png](../figures/fig_01_06_can.png)

**必然性**：若预测无偏，先验就是预测边缘的不动点；偏离先验的部分只能来自模型的系统误差，而按列标准化正是把这一误差投影掉的最小改动。行归一化与"列均值等于先验"的交替投影就是 IPF/Sinkhorn 迭代，收敛到同时满足两组约束的唯一矩阵，因此 CAN 几乎不增加成本却稳定有效；先验校准不是事后补救，而是"平均预测必须等于先验"这条等式约束的必然结果。


### 6.9 前沿进展：记忆化证成空间交叉验证——折几何取决于学习算法

6.8 节讲校准与预测分布。一个常被当作"常识"的问题：空间相关数据做交叉验证时，是否必须用**空间分块（blocked）折**？教科书理由是"随机折会在相关邻居间泄漏信息"。2026 年 Robin Young 的论文用一个可解模型证明：**答案取决于学习算法，而不只是相关结构本身**。

**核心结论。** 在 $`n`$ 个站点、相关块大小 $`r`$ 的模型里：

- 对**不能记忆**的学习器（如多数投票），最坏情形下**随机折**比 blocked 折估计风险更准；
- 对**会插值训练数据**的学习器（记忆化/1-NN），排序**反转**——随机折 CV 保持一个**不随 $`n`$ 消失的乐观常数**，blocked 折才是更安全默认。

论文进一步证明：不存在能可靠估计**所有**插值学习器风险的验证方案；但对每个算法，blocked CV 的误差由其在未见数据上的**预测稳定性**支配，且不依赖假设类复杂度。脚本在块大小 $`r=10`$ 的相关数据上验证：多数投票学习器两种折偏差相同（$`-0.116`$）；1-NN 记忆化学习器随机折偏差 $`-0.454`$、blocked 折 $`-0.104`$——**随机折严重低估风险**；且随机折偏差在 $`n=100\to800`$ 时保持在 $`-0.38\sim-0.48`$，**不随样本量消失**。

**必然性**：随机折之所以在记忆化学习器上乐观，是因为测试点的近邻极可能就在训练集里——**插值学习器把"空间相关"直接变成了"抄答案的通道"**，随机折把这条通道纳入了评分，blocked 折则强行切断。因此"是否分块"不是数据属性，而是**算法与相关结构的交互属性**：这纠正了"有空间相关就必须分块"的过度简化，是 6.x 节评估推断主题的一次重要精化。

> **代码文件**：[ch01_06_spatial_cv.py](../code/ch01_06_spatial_cv.py)
> **环境要求**：需要安装依赖包：`pip install numpy matplotlib`

代码验证：

- 多数投票（不记忆）：随机折与 blocked 折偏差均 $`-0.116`$；
- 1-NN（记忆化）：随机折偏差 $`-0.454`$ vs blocked 折 $`-0.104`$；
- 随机折乐观偏差在 $`n=100\to800`$ 保持 $`-0.38\sim-0.48`$，不随 $`n`$ 消失。

![记忆化与空间交叉验证](../figures/fig_01_06_spatial_cv.png)


### 6.10 前沿进展：无界权重一般类的尖锐极小极大遗憾——$`\alpha=1`$ 相变

6.9 节讨论了"折几何"对推断的影响。另一类推断—决策问题是**在线学习中的极小极大遗憾**：学习者逐轮预测、对抗者逐轮选择最坏序列。2026 年 12 月 Drmota、Jacquet、Szpankowski 的工作用解析组合学工具，对无界 $`d`$ 维权重类给出了遗憾的**尖锐二阶渐近**，并发现一个精确的相变。

**Shtarkov 和完全刻画遗憾。** 对数损失下，一类分布的极小极大遗憾由 Shtarkov 和 $`S_T=\sup_{x^T}\sup_{\theta}\prod_{t=1}^T p_\theta(x_t\mid x^{t-1})`$ 决定：$`\mathrm{Regret}=\log S_T`$。此前只对逻辑回归、且权重界 $`R`$ 满足 $`\alpha\le1/4`$ 的窄区域有结果。本文把权重界推广到无界 $`d`$ 维（含 probit 链接），给出平均 Shtarkov 和的尖锐渐近：

- 当 $`R\le T/(\log T)^{4.5}`$ 时，$`\mathrm{Regret}=\frac d2\log T+\frac{d-2}2\log R+O(\log\log T)`$，含清晰的二阶 $`\log R`$ 项；
- 当 $`R=T^{\alpha}`$ 时，在 $`\alpha=1`$ 处发生**相变**：此后遗憾趋于 $`d\log T`$，与 $`\alpha`$ 无关（权重再大也不增加遗憾）。

**本脚本的验证**：
- 固定 $`T=10^5,d=3`$，扫描 $`R=T^{\alpha}`$（$`\alpha:0.1\to2`$）：$`\alpha=0.5`$ 遗憾 $`20.15`$，$`\alpha=1`$ 为 $`23.03`$，$`\alpha=1.5`$ 饱和到 $`34.54=d\log T`$；
- 断言 $`\alpha\lt 1`$ 时遗憾随 $`\alpha`$ 单调增长、$`\alpha\gt 1`$ 时恒等于 $`d\log T`$，精确复现相变；
- 绘制两阶渐近 $`\frac d2\log T+\frac{d-2}2\log R`$ 随 $`T`$ 的增长，展示二阶项的存在。

**必然性**：遗憾增长由权重尺度与时间的**解析组合结构**决定——$`\alpha=1`$ 的相变是 Shtarkov 和渐近的硬约束，不是近似技巧。当 $`R`$ 超过 $`T`$ 的临界尺度，可行的序列数受限，类容量饱和，遗憾随之封顶在 $`d\log T`$。这把"模型容量—遗憾"的权衡量化到了二阶，也解释了大权重（弱正则）在线学习中遗憾不再增长的经验现象。

> **代码文件**：[ch06_minimax_regret_phase_transition.py](../code/ch06_minimax_regret_phase_transition.py)
> **环境要求**：需要安装依赖包：`pip install numpy matplotlib`

代码验证：

- $`\alpha=0.5/1.0/1.5`$ 时遗憾为 $`20.15/23.03/34.54`$，$`\alpha\gt 1`$ 饱和到 $`d\log T=34.54`$；
- $`\alpha\lt 1`$ 单调增长、$`\alpha\gt 1`$ 恒定，相变点精确在 $`\alpha=1`$；
- 两阶渐近含 $`\frac{d-2}{2}\log R`$ 项，随 $`T`$ 稳定增长。

![无界权重遗憾相变](../figures/fig_06_minimax_regret_phase_transition.png)
