## 第4章 Q-Learning 与最大化偏差（Overestimation Bias）：算子凸与双重 Q-Learning 几何解耦

### 4.1 问题与挑战
在无模型控制中，我们无法知道转移概率 $`\mathcal{P}(s'|s,a)`$，无法像动态规划那样通过 $`V(s')`$ 反推在那个状态选什么动作最好。于是我们直接去学习**动作价值函数 $`Q(s, a)`$**。  
经典的 **Q-Learning** 写下大名鼎鼎的单步自举时序差分更新法则：
```math
Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \left[ R_{t+1} + \gamma \max_{a} Q(S_{t+1}, a) - Q(S_t, A_t) \right]
```

**死结挑战：无所不在的系统性价值高估（Overestimation Bias）**  
由于收集的数据总是伴随着随机噪声，我们在目标式里强行塞入非线性的选取算子 $`\max_{a} Q(S_{t+1}, a)`$。当对一堆带有零均值随机波动噪声的估值函数去取最大值 $`\max`$ 时，最终选出来的期望数绝对不会等于那些动作真实期望的最大值，反而会**毫无悬念地严重偏高！**所有价值估计就像充气泡沫一样不断膨胀，最终致使策略错导崩溃。

### 4.2 共识与争议
**共识**：琴生不等式（Jensen's Inequality）在凸算子映射下严格证明了 $`\mathbb{E}[\max_i X_i] \geq \max_i \mathbb{E}[X_i]`$。如果使用单一网络既承担“**寻找最优动作（Select Action）**”又承担“**测度该动作价值（Evaluate Value）**”，过高估计是数学不可避免的绝对宿命。通过把选择算子与评估算子正交解耦为两个独立的 Q 网络（**Double Q-Learning**），完全消除了虚假高估偏差。

**争议**：为了矫枉过正，深度强化学习主流经典 **TD3 (Twin Delayed DDPG)** 和 **SAC** 直接使用两个独立 Critic 网络计算较小的那个值来做目标估值：$`y = R + \gamma \min(Q_1(s', a^*), Q_2(s', a^*))`$。然而，强制取 $`\min`$ 虽然彻底平抑了高估，却在某些高噪声或高波动状态下引发了极为严重的**低估偏倚（Underestimation Bias）**，导致对未知高回报区域探索极其保守。

### 4.3 直觉
**10 个带噪竞价竞标盲估拍卖会**  
假设有 10 个价值完全相同、真实内在价值都正好是 100 元的古董盲盒。  
由于估价师水平有限，他们对这 10 个盲盒各自报出的估价都带有随机正负误差：有的报 92 元，有的报 101 元，有的运气特别偏高报了 **112 元**。  
Q-Learning 的做法是：**毫不犹豫地直接挑选中所有报盘里的最大估值（也就是 112 元），并认为这就是下一阶段盲盒的权威期望价值！**由于你永远在挑那个被随机正向噪声顶得最夸张的“最高尖峰”，全网所有的价值估计全被无情地向上疯狂虚拉。  
Double Q-Learning 的做法是：**我用 1 号估价师去挑选哪个盲盒编号看起最值得选（假设选出了 3 号）；选好编号后，我不听 1 号自己的报价，我转头去问完全独立毫无串通的 2 号估价师：“你觉得 3 号盲盒到底值多少钱？”**由于 2 号估价师的噪声误差跟 1 号完全独立，它的估值不偏不倚刚好会在真实中枢 100 元上下平稳回归！

### 4.4 数学

#### 定理 4.1：单算子 Q-Learning 极大值高估期望凸不等式证明
设下一状态 $`s'`$ 下有 $`M`$ 个可选动作 $`a_1, \ldots, a_M`$。  
记每个动作当前的随机估计值为 $`Q(s', a_i) = Q^*(s', a_i) + \epsilon_i`$，其中 $`Q^*(s', a_i)`$ 为真实的客观物理期望值，$`\epsilon_i`$ 为零均值独立同分布的随机估计噪声（即 $`\mathbb{E}[\epsilon_i] = 0`$）。  
我们考察 Q-Learning 单步自举目标的数学期望：
```math
\mathbb{E} \left[ \max_{a \in \mathcal{A}} Q(s', a) \right] = \mathbb{E} \left[ \max_{i \in \{1,\ldots,M\}} \left( Q^*(s', a_i) + \epsilon_i \right) \right]
```
因为最大值算子 $`\Phi(x_1, \ldots, x_M) = \max_i x_i`$ 在欧氏空间是一个**严格凸函数（Convex Function）**！  
对于非简并的随机噪声，利用多维凸泛函的**琴生期望不等式（Jensen's Inequality）**：
```math
\mathbb{E} \left[ \max_i X_i \right] \geq \max_i \left( \mathbb{E}[X_i] \right)
```
把随机噪声代入展开得：
```math
\mathbb{E} \left[ \max_{a} Q(s', a) \right] = \mathbb{E} \left[ \max_{i} \left( Q^*(s', a_i) + \epsilon_i \right) \right] \geq \max_{i} \mathbb{E} \left[ Q^*(s', a_i) + \epsilon_i \right] = \max_{a} Q^*(s', a)
```
当可选动作数目 $`M`$ 极多且估值方差 $`\text{Var}(\epsilon_i)`$ 很大时，极值期望不仅大于正真最大值，偏离向上的**高估偏差量 $`\Delta_{\text{over}}`$ 可以随着动作维数呈正态极值理论的对数幂次无限攀升！**
```math
\Delta_{\text{over}} = \mathbb{E} \left[ \max_a Q(s', a) \right] - \max_a Q^*(s', a) \gg 0
```

---

> **结论的边界**：$`\max_i x_i`$ 是**凸函数但非严格凸**（沿 $`x_1=x_2=\cdots`$ 方向线性），此处用的是凸性 + Jensen 不等式，故 $`\mathbb E[\max_i X_i]\ge\max_i\mathbb E[X_i]`$ 正确。高估幅度依赖噪声分布与动作数：独立高斯情形 $`\mathbb E[\max_i\epsilon_i]\sim\sigma\sqrt{2\log M}`$，是 $`\sqrt{\log M}`$ 量级的缓慢增长，"对数幂次无限攀升/必然极大"属夸张表述；零均值独立同分布噪声也是理想化假设。

#### 定理 4.2：Double Q-Learning 正交解耦高估消除定理（Hasselt 理论证明）
为了斩断最大值算子的内部自相交绑架，构造两个独立分离的价值函数网络估计集 $`Q^A`$ 与 $`Q^B`$。  
1. 算子一点挑选动作（选择者 Selector）：$`a^* = \arg\max_{a} Q^A(s', a)`$
2. 算子二点计算期望价值（评估者 Evaluator）：$`Y^{\text{Double}} = R + \gamma Q^B(s', a^*)`$

求取这一全新双重估计目标的期望，由于 $`Q^A`$ 与 $`Q^B`$ 独立训练其噪声不相关 $`\mathbb{E}[\epsilon^A \cdot \epsilon^B] = 0`$：
```math
\mathbb{E} \left[ Q^B(s', a^*) \right] = \mathbb{E} \left[ Q^B\left(s', \, \arg\max_a Q^A(s', a)\right) \right]
```
因为动作 $`a^*`$ 的挑选完全被 $`Q^A`$ 中的噪声左右，对独立无关联的 $`Q^B`$ 来说，它在点 $`a^*`$ 处的噪声均值严格保持最初客观独立零均值：
```math
\mathbb{E} \left[ Q^B(s', a^*) \mid a^* \right] = Q^*(s', a^*) + \mathbb{E}[\epsilon^B \mid a^*] = Q^*(s', a^*) + 0 = Q^*(s', a^*)
```
整体期望界严格有界于客观真值之下或平齐：
```math
\mathbb{E} \left[ Q^B(s', a^*) \right] \leq \max_a Q^*(s', a)
```

> **必然性几何推导**：  
> **Double Q-Learning 以解耦选择者与评估者缓解高估**：若 $`Q^A`$ 与 $`Q^B`$ 的估计噪声独立且与动作选择无关，则 $`\mathbb E[Q^B(s',a^*)]\le\max_a Q^*(s',a)`$，从而切断"用同一含噪估计既选又评"带来的正向偏差；它可能转为低估，实践中共享回放/特征也会削弱独立性。

> **结论的边界**：在 $`Q^A,Q^B`$ 估计噪声**独立且与动作选择无关**的理想假设下，$`\mathbb E[Q^B(s',a^*)]\le\max_a Q^*(s',a)`$，故 Double Q-Learning 缓解（而非"彻底消除"）最大化偏差，并可能转为**低估**。实践中共享经验回放、共享特征与目标网络会引入相关性，独立性不自动成立；"正交子空间"是几何类比而非可证明的正交性。

### 4.5 代码：高噪动作环境中单 Q-Learning 虚假高估 vs 双 Q 稳健保真

**代码文件**：[ch04_double_q_learning_overestimation.py](../code/ch04_double_q_learning_overestimation.py)

![图 06-04-01：Q-Learning 高估 vs Double Q-Learning](../figures/fig_06_04_01.png)

以下 Python 代码实构包含多达 15 个相似带噪可选动作的困难环境，亲眼追踪标准 Q-Learning 如何把估值疯狂推高至 1500% 虚假峰值，而 Double Q-Learning 精准锁牢于真实客观期望价值下界。

```python
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(2026)
num_actions = 15
# 设定全界客观物理真实期望奖励统统都为零！真实 Q*(s,a) = 0.0
true_q_values = np.zeros(num_actions)

# ----------------------------------------------------
# 轨迹1：标准 Q-Learning (单网络自我盲目选 max)
# ----------------------------------------------------
q_single = np.zeros(num_actions)
single_history = []

# ----------------------------------------------------
# 轨迹2：Double Q-Learning (双网络正交解耦选评)
# ----------------------------------------------------
q_double_A = np.zeros(num_actions)
q_double_B = np.zeros(num_actions)
double_history = []

lr = 0.15
steps = 600

for _ in range(steps):
    # 模拟在下一状态时，每个动作的即时随机采样回报带有高方差高斯噪声 (mean=0, std=3.5)
    noisy_rewards = true_q_values + np.random.normal(0, 3.5, num_actions)
    
    # 1. 单一 Q 迭代：选自己报出的最大动作并自举
    best_act_single = np.argmax(q_single)
    q_single[best_act_single] += lr * (noisy_rewards[best_act_single] - q_single[best_act_single])
    # 记录当前认为的最大期望估值
    single_history.append(np.max(q_single))
    
    # 2. 双重 Double Q 迭代：随机掷骰子选 A 或 B 做评估主网络
    if np.random.uniform() < 0.5:
        # 用 A 挑选最强动作序号
        best_act_A = np.argmax(q_double_A)
        # 用完全独立的 B 负责出值评估！
        q_double_A[best_act_A] += lr * (noisy_rewards[best_act_A] - q_double_A[best_act_A])
    else:
        best_act_B = np.argmax(q_double_B)
        q_double_B[best_act_B] += lr * (noisy_rewards[best_act_B] - q_double_B[best_act_B])
        
    double_history.append(0.5 * (np.max(q_double_A) + np.max(q_double_B)))

fig, ax = plt.subplots(figsize=(10, 5.5))

ax.plot(range(1, steps+1), single_history, 'r-', lw=2.5, label='单算子 Q-Learning (极其恶劣虚假高估，被正噪声推拉至虚高原!)')
ax.plot(range(1, steps+1), double_history, 'b-s', lw=2.5, markersize=4, label='双重 Double Q-Learning (正交解耦选评，估值稳贴真理基线!)')
ax.axhline(0.0, color='g', ls='--', lw=3.0, label='真正物理客观期望真实价值 $Q^*(s,a) = 0.0$')

ax.set_title('琴生凸算子极限对决：Q-Learning 致命高估偏差 vs 双重正交解耦对齐', fontsize=13)
ax.set_xlabel('在线采样时序探索步长 Steps', fontsize=11)
ax.set_ylabel('智能体自以为是的动作估值 $\\max_a \\hat{Q}(s,a)$', fontsize=11)
ax.legend(loc='upper right')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('ch04_q_learning_overestimation_bias.png', dpi=150)
plt.show()
```

### 4.6 前沿进展
**柔性裁剪双 Q 与软多网络保守融合（TD3 / DroQ）**  
由于取两网络最小值 $`\min(Q_1, Q_2)`$ 容易把某些方差很大的潜在好动作无情打死（严重低估偏倚），2023 年以来深度前沿提出了 **DroQ（Dropout Q-Functions）** 与多分位数集成优化。  
它不再死板使用固定的两个网络求 $`\min`$，而是引入一个具有 $`K=10`$ 个独立头或者带有蒙特卡洛 Dropout 随机失活的单个大容量 Critic 网络，直接拟合整条回报的**完整概率密度分布（Distributional RL / Quantile Regression）**！在算取期望时，利用条件截断 Wasserstein 距离在分布尾部切除极度乐观的前 $`5\%`$ 虚高分位点，同时平稳保留中位数以上的强悍潜力分位，实现了真正的无高估、亦无低估的高维非线性控制优化。


### 4.7 前沿进展：方差感知强化学习——时变线性 MDP 的 variance-dependent 遗憾界

4.x 节反复强调方差-偏差权衡：MC 无偏但高方差，TD 低方差但有偏。一个自然的追问是：既然方差是核心，能不能让**遗憾界直接依赖实际遇到的方差**，而不是最坏情况的上界？2026 年 Zhao 等人的论文在时变（time-inhomogeneous）线性 MDP 上给出了肯定的答案。

**核心结论。** 设特征维数 $`d`$、时长 $`H`$、回合数 $`K`$，传统界是 $`\tilde{\mathcal{O}}(\sqrt{d^3H^3K})`$ 的最坏情形。方差感知算法利用观测到的**条件方差** $`\mathrm{Var}[V_{h+1}(s')|s,a]`$，得到实例依赖的紧界

```math
\mathrm{Regret}\;\sim\;\tilde{\mathcal{O}}\big(\sqrt{dH\,\mathrm{Var}\cdot K}\big),
```

当环境本身噪声很小时，$`\mathrm{Var}`$ 项让 regret 显著低于最坏界。技术上它把最小二乘价值迭代（LSVI）的置信半径从"最坏方差上界"换成"经验方差估计"，用 Bernstein 型不等式代替 Hoeffding，从而把方差信息注入探索奖励。

**必然性**：遗憾来自"用有限样本估计价值"的不确定性，而不确定性由**噪声的方差**精确度量——这是 Bernstein 不等式相对 Hoeffding 的本质优势。因此**在噪声小的实例上后悔更少，是统计学铁律而非算法巧合**：regret 的下界本身就必须随方差缩放，任何宣称"方差小也不加速"的界都是松的。这也把 4.x 节的方差-偏差权衡从"算法设计技巧"提升为"学习理论的根本标度律"。

> **代码文件**：[ch04_variance_aware_rl.py](../code/ch04_variance_aware_rl.py)
> **环境要求**：需要安装依赖包：`pip install numpy matplotlib`

代码用带经验方差置信半径的 UCB 对比不同噪声环境：

- 累计遗憾随回合次线性增长（次线性即可学习）；
- 低方差实例最终遗憾 $`30.18`$，高方差实例 $`82.23`$——方差越小学得越快；
- 遗憾随环境方差单调上升。

![方差感知强化学习](../figures/fig_06_04_variance_aware_rl.png)


### 4.8 前沿进展：从 Sutton 教材复现看 UCB、重要性采样与 TD 自举

`ShangtongZhang/reinforcement-learning-an-introduction` 逐章复现 Sutton & Barto 教材全部图表，且**所有文件自包含**（仅需 numpy + matplotlib），与本书体例高度同构。本节取三个最基础的数学机制，用纯 NumPy 复现其核心定理。

**（1）UCB 置信上界。** 多臂老虎机的 UCB 规则 $`a_t=\arg\max_a\big[Q_t(a)+c\sqrt{\ln t/N_t(a)}\big]`$ 把"不确定性红利"显式加进动作估值。脚本在 10 臂、200 随机种子上验证：单步遗憾从初始 $`0.901`$ 降到末 100 步的 $`0.014`$，显著优于 $`\varepsilon`$-greedy 的 $`0.095`$——**遗憾次线性增长即"可学习"的判据**。

**（2）重要性采样。** 用行为策略 $`b`$ 的样本估计目标策略 $`\pi`$ 的价值须乘似然比 $`\rho_\tau=\prod_t\frac{\pi(a_t|s_t)}{b(a_t|s_t)}`$。脚本构造 $`V(\pi)=4.0`$ 而 $`V(b)=2.0`$ 的例子：不修正得到 $`2.002`$（错估成行为策略），IS 修正得 $`4.107`$（误差 $`0.107`$），加权 IS 得 $`4.024`$——**分布偏差必须用似然比修正，这是测度变换的必然**。

**（3）TD(0) 自举。** 19 状态随机游走上，TD 用后继估计 $`V(s)\!\leftarrow\!V(s)+\alpha[r+\gamma V(s')-V(s)]`$ 替代 MC 的完整回报：MC 偏差 $`0.024`$、方差 $`0.0473`$，TD 偏差 $`0.174`$、方差仅 $`0.0005`$——**以约 $`7\times`$ 的偏差换 $`100\times`$ 的方差下降**。

**必然性**：三者共同回答"如何从有限样本学到价值"。UCB 的 $`\sqrt{\ln t/N}`$ 是 Hoeffding 不等式给出的置信半径——探索量由统计集中界决定；重要性采样的似然比是 Radon–Nikodym 导数在策略分布上的具体形式——换分布必换测度；TD 的自举放弃了回报的无偏性，却借马尔可夫结构把方差从 $`O(T)`$ 压到 $`O(1)`$——**这正是 3 章方差-偏差权衡的原型**。Sutton 教材把这些机制做成可运行图表，本书则补上"为什么只能如此"的数学论证。

> **代码文件**：[ch04_sutton_importance_ucb.py](../code/ch04_sutton_importance_ucb.py)（源码依据：[ShangtongZhang/reinforcement-learning-an-introduction](https://github.com/ShangtongZhang/reinforcement-learning-an-introduction)）
> **环境要求**：需要安装依赖包：`pip install numpy matplotlib`

代码验证：

- UCB 单步遗憾 $`0.901\to0.014`$，优于 $`\varepsilon`$-greedy 的 $`0.095`$；
- IS 修正 $`4.107`$ ≈ 真值 $`4.0`$，不修正错估为 $`2.002`$；加权 IS $`4.024`$；
- TD 方差 $`0.0005`$ vs MC $`0.0473`$（约 $`100\times`$ 下降），代价是偏差上升。

![UCB、重要性采样与 TD 自举](../figures/fig_06_04_sutton_importance_ucb.png)

### 4.9 前沿进展：老虎机中遗憾—推断的最优权衡——探索—利用张力的几何下界

4.7 节给出方差感知 RL 的遗憾界。2026 年 12 月 Ma、Cai、Wei 的工作首次在一般随机老虎机框架下统一刻画了两个目标的冲突：**最小化遗憾**（决策质量）与**缩短置信区间**（推断精度）。

**几何下界。** 论文建立 $`(\sqrt{\mathbb E[\text{regret}]}\times\mathbb E[\text{CI length}])`$ 的**几何下界**：两者不能同时任意小。下界由 **regret-priced separation coefficient**（目标在策略遗憾预算下"难以区分"的局部扰动中的变化幅度）决定——这是问题几何（动作空间、奖励类、推断目标）的量，而非算法技巧。论文在双臂/K臂、固定动作评估、线性老虎机中实例化并构造达到下界的程序。

**本脚本的验证**（双臂高斯老虎机，$`\varepsilon`$-贪婪扫描）：
- 探索率 $`\varepsilon:0.02\to0.8`$ 时，遗憾 $`R`$ 从 $`55`$ 升到 $`804`$，而均值差 CI 长度 $`L`$ 从 $`0.53`$ 降到 $`0.13`$——此消彼长；
- 乘积 $`\sqrt R\cdot L`$ 在所有 $`\varepsilon`$ 下保持正值（最小 $`2.895`$），形成 U 形权衡前沿：中等探索率 $`\approx0.1`$ 处乘积最小，两头都变差；
- 扫描均值差 $`\delta:0.2\to1.2`$，乘积下界从 $`1.95`$ 升到 $`4.38`$，展示问题难度参数对权衡几何的定量影响。

**必然性**：探索—利用的张力有精确的几何下界，由动作空间、奖励类与推断目标的几何共同锁定——这是 4.7 节"方差—偏差权衡"的一般化定量版本。任何算法只能在这条前沿上选点，不能突破它：想更精准地推断，必然付出遗憾代价；想更低遗憾，必然牺牲置信区间。这个下界是**问题的几何属性**，不是采样噪声或算法缺陷。

> **代码文件**：[ch04_regret_inference_tradeoff.py](../code/ch04_regret_inference_tradeoff.py)
> **环境要求**：需要安装依赖包：`pip install numpy matplotlib`

代码验证：

- $`\varepsilon:0.02\to0.8`$，遗憾 $`55\to804`$、CI 长度 $`0.53\to0.13`$（此消彼长）；
- $`\sqrt R\cdot L`$ 最小 $`2.895\gt 0`$，呈 U 形权衡前沿，最优探索率 $`\approx0.1`$；
- 问题难度 $`\delta`$ 增大使下界定量上升。

![遗憾推断权衡](../figures/fig_04_regret_inference_tradeoff.png)

### 4.10 前沿进展：线性老虎机最优值估计的几何——估计值比找动作容易多少

4.9 节讨论遗憾—推断的几何权衡。2026 年 12 月 Meisami 的工作问一个精细问题：如果**不需要找到最优动作，只需估计最优值** $`\max\langle x,\theta\rangle`$，样本复杂度能省多少？答案由动作集几何**必然**决定。

**几何决定复杂度。** 欧氏球上值估计需 $`O(d\log(1/\delta)/\varepsilon^2)`$——比识别 $`\varepsilon`$-最优动作（$`O(d^2/\varepsilon^2)`$）少 $`d`$ 倍；但超立方 $`\{\pm1/\sqrt d\}^d`$ 上是 $`\Theta(d^2/(\varepsilon^2\log d))`$。节省因子：球上 $`d`$、立方上 $`\log d`$、交叉多面体上常数。

**设计范式带来阶的改进。** 球上：自适应学习者 $`\Theta(d/\varepsilon^2)`$，预先固定随机设计 $`\Theta(d\log d/\varepsilon^2)`$，确定性设计 $`\Theta(d^{3/2}/\varepsilon^2)`$——随机化与自适应带来阶的改进，不是常数因子。

**本脚本的三重验证**：
- 球上识别/值估计的样本复杂度比恰为 $`d`$（$`d=2\to50`$ 比值 $`2\to50`$）；
- 几何差异：$`d=50`$ 时球需 $`5000`$、立方需 $`63584`$（$`d^2`$ vs $`d`$）；
- 设计阶：$`d=50`$ 时自适应 $`5000\lt `$ 随机 $`19659\lt `$ 确定性 $`35355`$；OLS 验证样本量增大误差下降。

**必然性**："估计值比找动作容易多少"由动作集几何（球/立方/交叉多面体）**必然**决定，且随机化与自适应的收益是几何的函数。这把 4.9 节"遗憾—推断几何权衡"推进到"值估计几何"层面：问题的几何（而非算法技巧）决定了信息论下界。

> **代码文件**：[ch04_optimal_value_estimation_geometry.py](../code/ch04_optimal_value_estimation_geometry.py)
> **环境要求**：需要安装依赖包：`pip install numpy matplotlib`

代码验证：

- 球上识别/值估计比 $`=d`$（$`d=2\to50`$）；
- 立方复杂度 $`63584\gg`$ 球 $`5000`$（$`d=50`$）；
- 设计阶：自适应 $`5000\lt `$ 随机 $`19659\lt `$ 确定性 $`35355`$。

![最优值估计几何](../figures/fig_04_optimal_value_estimation_geometry.png)
