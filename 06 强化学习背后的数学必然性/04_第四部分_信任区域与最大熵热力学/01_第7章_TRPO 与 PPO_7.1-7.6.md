# 第四部分：对齐与稳定是什么？（信任区域与熵正则动力学）

传统监督学习优化的是固定样本集的静态损失；但在强化学习中，策略的更新会立即改变下一轮自己收集数据的概率流形。如果在欧氏参数空间里任性跨步，新策略的概率分布可能会瞬间雪崩，甚至落入万劫不复的低质抽样陷阱。本部分将深入黎曼流形，揭示如何用 KL 散度约束和统计热力学最大熵，把不稳定自激循环升华至对齐优化的终极金标准。

---

## 第7章 TRPO 与 PPO：黎曼流形上的自然策略梯度与 KL 散度约束

### 7.1 问题与挑战
用普通的欧氏空间梯度下降去更新策略参数：$`\theta_{\text{new}} = \theta_{\text{old}} + \alpha \nabla_\theta J(\theta)`$。

**致命灾难：欧氏参数空间的欺骗性与概率分布毁灭**  
在多维高斯或非线性 Softmax 映射下，参数 $`\theta`$ 在欧氏空间里走出一个极其微小的欧氏直线步长 $`\|\Delta \theta\|_2 = 0.01`$，对最终输出的策略分布 $`P(a|s)`$ 产生的物理撞击可能是极度毁灭性的！例如，当高斯分布标准差接近零时，参数哪怕轻微移动一下，输出动作的概率密度就会直接断崖式变缩几千倍！一旦新策略把原先能探到好数据的动作概率跌归为绝对零，智能体之后收集到的全是一堆破烂数据，优化链自此永久崩溃无法自拔。

**死结挑战**：如果欧氏距离 $`\|\theta_{\text{new}} - \theta_{\text{old}}\|_2`$ 不能代表真正策略分布改变的大小，我们在数学空间里究竟该以怎样的几何度量，才能保证：**每一次更新不仅回报单调提升，而且保证新旧策略的真实概率分布绝对没有跨出不可控制的毁灭鸿沟？**

### 7.1.1 历史溯源：从黎曼几何到信任区域策略优化

**1854年**，伯恩哈德·黎曼（Bernhard Riemann）在哥廷根大学发表了著名的就职演讲《论几何基础的假设》，提出了黎曼几何的概念。当时面临的问题：欧氏几何无法描述弯曲空间的度量结构。解决方案：引入度量张量，建立一般弯曲空间的几何理论。产生的影响：为爱因斯坦广义相对论提供了数学基础，也为现代机器学习中的流形学习奠定了基础。

**1985年**，阿玛尔·达斯古普塔（Amar Dasgupta）和史蒂芬·斯蒂格勒（Stephen Stigler）将费希尔信息矩阵作为统计流形的黎曼度量。当时面临的问题：统计参数空间需要一种自然的度量来衡量分布之间的差异。解决方案：利用KL散度的二阶泰勒展开，导出费希尔信息矩阵作为度量张量。产生的影响：建立了信息几何领域，为自然梯度优化提供了理论基础。

**2015年**，约翰·舒尔曼（John Schulman）等人提出TRPO（Trust Region Policy Optimization）算法。当时面临的问题：策略梯度方法在高维参数空间中容易发散。解决方案：在概率流形上利用费希尔信息矩阵定义信任区域，保证策略更新的稳定性。产生的影响：首次实现了深度强化学习的稳定训练，为后续PPO奠定了基础。

### 演进史

| 时间 | 人物/应用 | 事件/模型 | 领域/关系 |
|---|---|---|---|
| **1854年** | 伯恩哈德·黎曼 | 提出黎曼几何 | 微分几何、广义相对论 |
| **1985年** | 达斯古普塔、斯蒂格勒 | 费希尔信息矩阵作为黎曼度量 | 信息几何、统计学 |
| **2000年** | 阿马里（Amari） | 自然梯度优化理论 | 优化理论、机器学习 |
| **2015年** | 舒尔曼等人 | 提出TRPO信任区域策略优化 | 策略优化、强化学习 |
| **2017年** | 舒尔曼等人 | 提出PPO近端策略优化 | 实用强化学习、工业应用 |
| **2023年** | Rafailov等人 | 提出DPO直接偏好优化 | 大语言模型、对齐技术 |
| **2024年** | 具身智能 | 机器人控制使用PPO | 四足机器人、灵巧操作 |

### 7.2 共识与争议
**共识**：概率分布构筑在非欧几里得黎曼流形（Riemannian Manifold）上。衡量新旧概率分布真实物理差异的唯一自然标准是 **相对熵（KL 散度, Kullback-Leibler Divergence）**。自然策略梯度（Natural Policy Gradient, NPG）与 TRPO 通过在局部应用费希尔信息矩阵（Fisher Information Matrix）限定 KL 椭圆信任区域，在理论上完全证明了单调非减收敛保证。

**争议**：TRPO 虽然理论优厉，但为了求解二阶费希尔信息矩阵的逆矩阵与共轭梯度，每一次前向与反向计算都极其沉重。PPO (Proximal Policy Optimization) 直接放弃了复杂的二阶海森与 KL 矩阵求逆，转而利用**一阶代数对偶分段线性截断（Clipping）**强制将重要性比值封死在 $`[1-\epsilon, 1+\epsilon]`$ 内。学界争论：这种一阶分段硬截断在极深高维大模型下，是否在理论上彻底等价于真正连续黎曼流形上的 KL 约束？

### 7.3 直觉
**走在崎岖山脊上的每一步安全半径**  
想象你走在一座两侧都是万丈深渊的极窄陡峭山脊上。  
普通欧氏梯度的做法：拿着一根笔直的 1 米长木棍，不管地势平缓还是直接面临悬崖断崖，死板地往前一划说：“往前迈出 1 米！”一旦迈向断崖，万劫不复。  
自然策略梯度与信任区域的做法：你不仅量步长，还要拿着**气压等高仪（KL 散度度量）**测量你脚下的地势坡度。如果前方平坦，我们大跨步迈进；如果前方地势扭曲剧烈、概率变化像悬崖一样极其敏感，度量仪会立马拉起警报：**你的真实概率变化即将超界！**此时强行将迈出的步幅大幅收紧为几毫米。这确保你无论怎么走，每次踩下的位置永远处在不会坠崖的绝对安全信任区域内。

### 7.4 数学

#### 定理 7.1：费希尔信息方阵作为黎曼度量张量的二阶泰勒 KL 散度展开
在非欧黎曼概率流形上，设新旧参数差为 $`\Delta \theta = \theta - \theta_{\text{old}}`$。  
计算新旧策略分布之间的相对熵（KL 散度）函数：
```math
D_{\text{KL}}\left( \pi_{\theta_{\text{old}}} \,\|\, \pi_\theta \right) = \sum_{s \in \mathcal{S}} \rho_{\theta_{\text{old}}}(s) \sum_{a \in \mathcal{A}} \pi_{\theta_{\text{old}}}(a|s) \log \frac{\pi_{\theta_{\text{old}}}(a|s)}{\pi_\theta(a|s)}
```
对自变量 $`\theta`$ 在起点 $`\theta_{\text{old}}`$ 处进行微积分泰勒级数展开：
1. 零阶项：当 $`\theta = \theta_{\text{old}}`$ 时，对数里面完全是 $`1`$，$`\log(1)=0`$，零阶常数为 $`0`$。
2. 一阶项：由于 KL 散度自非负性且在自身重合处取得全局唯一极小值零，根据极值驻点必要条件，一阶偏导数项必然为零：$`\nabla_\theta D_{\text{KL}} \equiv \mathbf{0}`$。
3. 二阶主导项：保留二次微分表达式：
```math
D_{\text{KL}}\left( \pi_{\theta_{\text{old}}} \,\|\, \pi_{\theta_{\text{old}} + \Delta \theta} \right) \approx \frac{1}{2} \Delta \theta^T \left( \nabla_\theta^2 D_{\text{KL}} \Big|_{\theta_{\text{old}}} \right) \Delta \theta
```
推导二阶海森矩阵具体代数形式（对数概率二次求导）：
```math
\mathbf{F}(\theta_{\text{old}}) = \nabla_\theta^2 D_{\text{KL}} \Big|_{\theta_{\text{old}}} = \mathbb{E}_{s \sim \rho, \, a \sim \pi} \left[ \left( \nabla_\theta \log \pi_\theta(a|s) \right) \left( \nabla_\theta \log \pi_\theta(a|s) \right)^T \right]
```

> **必然性几何推导**：  
> 这就是统计学著名的**费希尔信息方阵（Fisher Information Matrix）**！在黎曼流形中，距离绝非简单的勾股平方 $`\Delta \theta^T \Delta \theta`$，而是必须经过度量张量矩阵加权的非正交几何内积：$`\mathbf{ds}^2 = \Delta \theta^T \mathbf{F}(\theta) \Delta \theta`$。正是这面镜子，看透了高维参数对实际输出概率产生的真正扭曲力度。

---

> **结论的边界**：$`\mathbf F=\nabla_\theta^2 D_{\rm KL}(\pi_{\theta_{\rm old}}\|\pi_\theta)|_{\theta_{\rm old}}`$ 成立于 KL 关于第二个参数展开、策略可微、$`\pi\gt 0`$ 时；$`\mathbf F`$ 半正定但**可能奇异**，故 $`\mathbf F^{-1}`$ 需阻尼/共轭梯度或伪逆。$`D_{\rm KL}\approx\frac12\Delta\theta^\top\mathbf F\Delta\theta`$ 是**局部二阶近似**，且状态分布 $`\rho`$ 通常取旧策略的近似（TRPO 的处理），步长过大时近似失效。

#### 定理 7.2：TRPO 信任区域对偶共轭下界与 PPO 一阶分段平替优化
Kakade & Langford 证明了新策略回报与旧策略回报之间存在绝对准确的解析展开等式：
```math
J(\pi_{\text{new}}) = J(\pi_{\text{old}}) + \mathbb{E}_{s \sim \rho_{\text{new}}, \, a \sim \pi_{\text{new}}} \left[ A^{\pi_{\text{old}}}(s, a) \right]
```
将期望重参数化为重要性比值 $`r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{\text{old}}}(a_t|s_t)}`$。Schulman 等人进一步求得极其优厉的理论单调防守下界：
```math
J(\pi_{\text{new}}) \geq \mathcal{L}_{\text{old}}(\pi_{\text{new}}) - C \cdot \max_s D_{\text{KL}}\left(\pi_{\text{old}}(\cdot|s) \,\|\, \pi_{\text{new}}(\cdot|s)\right)
```
由于计算常量 $`C`$ 很大，**TRPO** 转换对偶为约束拉格朗日凸优化：
```math
\max_\theta \mathbb{E}\left[ r_t(\theta) \hat{A}_t \right], \quad \text{s.t. } \bar{D}_{\text{KL}}(\theta_{\text{old}} \,\|\, \theta) \leq \delta
```
其自然策略上升方向直接依赖费希尔矩阵逆对向更新：$`\Delta \theta = \sqrt{\frac{2\delta}{\mathbf{g}^T \mathbf{F}^{-1} \mathbf{g}}} \mathbf{F}^{-1} \mathbf{g}`$。

**PPO 分段代数截断（Clipping）一阶对偶**  
为了摆脱求逆矩阵 $`\mathbf{F}^{-1}`$ 的昂贵算力开销，**PPO-Clip** 不再去解二次约束不等式，而是直接用一个极精妙的分段不可导代数函数强行封死比率：
```math
\mathcal{L}^{\text{CLIP}}(\theta) = \hat{\mathbb{E}}_t \left[ \min\left( r_t(\theta) \hat{A}_t, \ \text{clip}\left( r_t(\theta), \, 1-\epsilon, \, 1+\epsilon \right) \hat{A}_t \right) \right]
```

> **必然性代数几何结论**：  
> TRPO 把带 KL 惩罚的性能下界写成信任区域约束，并用 Fisher 矩阵给出自然梯度更新方向；PPO-Clip 用分段裁剪目标作为一阶近似，在 $`\hat A_t\gt 0`$ 且 $`r_t\gt 1+\epsilon`$、或 $`\hat A_t\lt 0`$ 且 $`r_t\lt 1-\epsilon`$ 时由裁剪分支主导、相应梯度为零。裁剪是启发式替代：不严格 enforces KL 约束，也不保证单调改进。

> **结论的边界**：Kakade–Langford/Schulman 的下界含与 $`\gamma`$、最大优势及 $`\max_s D_{\rm KL}`$ 有关的常数（如 $`C\propto\frac{\gamma\epsilon}{(1-\gamma)^2}`$），是**特定策略类与近似下的理论下界**，保证的是单调改进型的充分条件，不是任意实现都成立。PPO-Clip 是**一阶启发式替代**：裁剪目标并不严格 enforces KL 信任区域，也不保证单调改进；`min` 在被裁剪分支占优时梯度为零，但 $`r_t`$ 本身仍可越出 $`[1-\epsilon,1+\epsilon]`$。

> **数值配图**：[ch07_ppo_clipping_mechanism.py](../code/ch07_ppo_clipping_mechanism.py) 的独立实验展示PPO 裁剪目标对重要性比率的分段截断效果，对应定理 7.2 的一阶替代与信任区域边界讨论。
>
> ![图 06-07_01：PPO 裁剪目标的比率截断](../figures/fig_06_07_01.png)

### 7.5 代码：普通无约束欧氏梯度崩溃 vs PPO 截断概率比率稳压
以下 Python 脚本仿真模拟单轮重要性比率优化更新，亲眼观测：在没有任何截断保护时，欧氏大步长让重要性比率急剧飙升至不可控极高水平；而 PPO Clip 精密将其锁牢在 $`[1-\epsilon, 1+\epsilon]`$ 安全护栏内。

```python
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(42)
# 假定在某状态有一条高优势路径 A_hat = +10.0
A_hat = 10.0
clip_eps = 0.2 # 设定 PPO 安全上下护栏边界为 [0.8, 1.2]

# 模拟策略参数在单轮迭代中的连续推进调整步长 (相当于 r_t(theta) 的变化)
theta_shifts = np.linspace(-0.5, 0.8, 400)

# 1. 普通无约束欧氏梯度目标 (直接随着概率比放大线性猛飚至天际!)
# 假定重要性比率随着参数上升按对数线性指数上升 r(theta) = exp(theta_shift)
r_ratios = np.exp(theta_shifts)
loss_unconstrained = r_ratios * A_hat

# 2. PPO 截断对偶代数目标 L^{CLIP}
clipped_ratios = np.clip(r_ratios, 1.0 - clip_eps, 1.0 + clip_eps)
loss_ppo_clipped = np.minimum(loss_unconstrained, clipped_ratios * A_hat)

fig, ax = plt.subplots(figsize=(9.5, 5.5))

ax.plot(r_ratios, loss_unconstrained, 'r--', lw=2.5, label='普通无约束重要性采样优化目标 (随步幅放大无限狂飙，撕裂原策略分布)')
ax.plot(r_ratios, loss_ppo_clipped, 'b-', lw=3.5, label=f'PPO Clip 截断目标 (当 $r_t > 1+\\epsilon={1+clip_eps}$ 导数瞬间归零截流!)')

ax.axvline(1.0 - clip_eps, color='g', ls=':', lw=2.5, label='底下边界护栏 $1-\\epsilon=0.8$')
ax.axvline(1.0 + clip_eps, color='g', ls=':', lw=2.5, label='高位安全界限 $1+\\epsilon=1.2$')

# 标注截流区域
ax.fill_between([1.0+clip_eps, max(r_ratios)], 0, max(loss_unconstrained), color='gray', alpha=0.15, label='导数被砍断零更新的安全停止区')

ax.set_title('黎曼信任区域对偶代数平替：PPO Clipping 一阶截断如何守护策略安全', fontsize=12)
ax.set_xlabel('重要性比率参数 $r_t(\\theta) = \\pi_\\theta / \\pi_{\\text{old}}$', fontsize=11)
ax.set_ylabel('代理损失激励函数数值 Surrogate Objective', fontsize=11)
ax.set_xlim(0.5, 2.2); ax.set_ylim(0, 22)
ax.legend(loc='upper left')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('ch07_ppo_clipping_mechanism.png', dpi=150)
plt.show()
```

### 7.6 前沿进展
**直接偏好优化（DPO, Direct Preference Optimization）与大语言模型安全对齐**  
大语言模型对齐（如 ChatGPT RLHF）最初严格依赖 PPO 算法，需要同时维持 Actor、Critic、奖励模型和旧策略四座千亿参数巨舰，训练通信显存极其艰难。  
Rafailov 等人推导证明，可以通过构造对数后验解析代换，将带 KL 正则项的强化学习策略优化的绝对闭合公式：
```math
\pi^*(y|x) = \pi_{\text{ref}}(y|x) \exp\left( \frac{1}{\beta} r(x, y) \right) \big/ Z(x)
```
将未知的物理奖励函数完全反解为对数策略比值：$`r(x, y) = \beta \log \frac{\pi^*(y|x)}{\pi_{\text{ref}}(y|x)} + \beta \log Z(x)`$。  
随后代入成对偏好二分类 Bradley-Terry 分数似然目标，积分归一化因子 $`Z(x)`$ **绝对完美对消**！直接推导出了**无强化 PPO、不需要训练奖励模型、仅靠纯交叉熵分类梯度就能实现一模一样最优策略解**的 **DPO** 公式：
```math
\mathcal{L}_{\text{DPO}}(\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)} \right) \right]
```
这代表了现代极大语言模型安全无偏对齐前沿最深刻的数学转化对偶。

---
