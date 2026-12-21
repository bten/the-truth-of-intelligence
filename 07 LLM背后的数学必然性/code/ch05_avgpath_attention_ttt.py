"""
平均之路：从 Attention 到 TTT、DeltaNet 与 MesaNet

核心内容：
1. 推广定义：把 v_i 换成条件分布 p(v|k_i) 的期望，Dirac 分布退回原始 Attention
2. 分布估计：p(v|k_i) = N(v; μ_W(k_i), σ²I)，只需缓存 K，V Cache 减半
3. 流式更新：在线 SGD 更新 W，形成以 W 为状态的 RNN（与 TTT 同构）
4. 两次平均：平均场 Σa_iμ_W(k_i) ≈ μ_W(Σa_i k_i)；加权平均 Σa_i k_i ≈ λq
5. 线性落点：μ_W(k)=Wk 给出 DeltaNet；解析解 + Decay 给出 MesaNet

参考：苏剑林《平均之路：从Attention到TTT》https://spaces.ac.cn/archives/11993
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm


def get_chinese_font():
    candidates = ['SimHei', 'Microsoft YaHei', 'SimSun',
                  'Noto Sans CJK SC', 'Source Han Sans SC', 'WenQuanYi Micro Hei']
    for name in candidates:
        try:
            fp = fm.FontProperties(family=name)
            actual = fm.findfont(fp)
            if actual and os.path.exists(actual):
                print(f"成功加载中文字体: {name}")
                return fp
        except Exception:
            continue
    if os.name == 'nt':
        for path in ['C:/Windows/Fonts/simhei.ttf',
                     'C:/Windows/Fonts/msyh.ttc',
                     'C:/Windows/Fonts/simsun.ttc']:
            if os.path.exists(path):
                return fm.FontProperties(fname=path)
    print("警告：未找到中文字体")
    return fm.FontProperties(family='DejaVu Sans')


chinese_font = get_chinese_font()
plt.rcParams['font.sans-serif'] = [chinese_font.get_name(), 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'


# ============================================================
# 0. 基础算子
# ============================================================

def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def rel_err(ref, out):
    return np.linalg.norm(out - ref) / (np.linalg.norm(ref) + 1e-12)


def standard_attention(q, K, V, scale=1.0):
    """o = Σ_i a_i v_i, a_i = softmax(q·k_i)"""
    a = softmax(scale * (K @ q))
    return a @ V, a


# ============================================================
# 1. 链式近似：Attention → 分布估计 → 平均场 → λq
# ============================================================

def mlp_forward(x, W1, b1, W2, b2):
    h = np.tanh(W1 @ x + b1)
    return W2 @ h + b2


def train_mlp(K, V, hidden=64, steps=3000, lr=0.02, seed=0):
    """用全批量梯度下降拟合 (k_i, v_i) -> v_i，得到 μ_W 的非线性版本"""
    rng = np.random.default_rng(seed)
    n, d = K.shape
    dv = V.shape[1]
    W1 = rng.normal(0, 1 / np.sqrt(d), (hidden, d))
    b1 = np.zeros(hidden)
    W2 = rng.normal(0, 1 / np.sqrt(hidden), (dv, hidden))
    b2 = np.zeros(dv)
    for _ in range(steps):
        h = np.tanh(K @ W1.T + b1)          # (n, hidden)
        out = h @ W2.T + b2                 # (n, dv)
        g = 2.0 * (out - V) / (n * dv)      # dL/dout
        gW2 = g.T @ h
        gb2 = g.sum(axis=0)
        gh = (g @ W2) * (1 - h ** 2)
        gW1 = gh.T @ K
        gb1 = gh.sum(axis=0)
        W1 -= lr * gW1
        b1 -= lr * gb1
        W2 -= lr * gW2
        b2 -= lr * gb2
    return W1, b1, W2, b2


def chain_experiment():
    """比较四个阶段的输出误差：原式 → 分布估计 → 平均场 → λq"""
    print("\n" + "=" * 66)
    print("实验一：平均之路四个阶段的误差累积")
    print("=" * 66)

    rng = np.random.default_rng(2026)
    n, d, dv = 16, 32, 8
    A = rng.normal(0, 1 / np.sqrt(d), (dv, d))
    K = rng.normal(0, 1, (n, d))
    V = K @ A.T + 0.05 * rng.normal(0, 1, (n, dv))   # v 近似是 k 的线性函数
    q = K[3] + 0.1 * rng.normal(0, 1, d)

    o_full, a = standard_attention(q, K, V, scale=0.5)

    # 线性 μ：岭回归解析解
    W = np.linalg.solve(K.T @ K + 1e-6 * np.eye(d), K.T @ V).T
    # 非线性 μ：MLP 全批量拟合
    W1, b1, W2, b2 = train_mlp(K, V, hidden=64, steps=4000, lr=0.02)

    mus = {
        '线性 μ(k)=Wk': lambda x: W @ x,
        '非线性 μ(k)=MLP(k)': lambda x: mlp_forward(x, W1, b1, W2, b2),
    }

    err_table = {}
    for name, mu in mus.items():
        o1 = sum(a[i] * mu(K[i]) for i in range(n))   # 分布估计
        s = a @ K
        o2 = mu(s)                                    # 平均场
        lam = (q @ s) / (q @ q)
        o3 = mu(lam * q)                              # 加权平均 -> μ(λq)
        err_table[name] = [rel_err(o_full, o1), rel_err(o_full, o2), rel_err(o_full, o3)]

        print(f"\n[{name}]")
        print(f"  阶段1  V -> μ_W(k)         相对误差 = {err_table[name][0]:.2e}")
        print(f"  阶段2  平均场 Σa_iμ(k_i)     相对误差 = {err_table[name][1]:.2e}")
        print(f"  阶段3  Σa_i k_i -> λq       相对误差 = {err_table[name][2]:.2e}")
        if name.startswith('线性'):
            gap = abs(err_table[name][1] - err_table[name][0])
            print(f"  [验证] 线性 μ 下平均场是恒等式，两阶段误差差 = {gap:.2e}")
            assert gap < 1e-12, "线性情形平均场应当精确成立"

    # ---- 绘图 ----
    labels = ['阶段0\n原式 (参考)', '阶段1\nV→μ_W(k)', '阶段2\n平均场', '阶段3\nΣa_ik_i→λq']
    fig, ax = plt.subplots(figsize=(9, 5.2))
    x = np.arange(4)
    width = 0.36
    colors = ['steelblue', 'coral']
    for i, (name, errs) in enumerate(err_table.items()):
        vals = [1e-16] + errs
        vals = [max(v, 1e-16) for v in vals]
        bars = ax.bar(x + (i - 0.5) * width, vals, width, label=name,
                      color=colors[i], alpha=0.85)
        for b, v in zip(bars, vals):
            txt = '0' if v <= 1e-15 else f'{v:.1e}'
            ax.text(b.get_x() + b.get_width() / 2, v * 1.5, txt,
                    ha='center', va='bottom', fontsize=9)
    ax.set_yscale('log')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel('相对输出误差（对数尺度）', fontsize=12)
    ax.set_title('平均之路：每引入一次平均，输出误差增长多少？', fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, axis='y', alpha=0.3)
    ax.set_ylim(1e-17, 100)
    plt.tight_layout()
    plt.savefig('fig_07_05_avgpath_chain.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\n[图] 已保存 fig_07_05_avgpath_chain.png")

    return err_table


# ============================================================
# 2. 平均场何时精确？Σa_i k_i 到底离 λq 有多远？
# ============================================================

def meanfield_experiment():
    print("\n" + "=" * 66)
    print("实验二：平均场的精确性 与 加权平均假设的失效程度")
    print("=" * 66)

    rng = np.random.default_rng(7)
    n, d = 16, 32
    K = rng.normal(0, 1, (n, d))
    q = rng.normal(0, 1, d)
    a = softmax(2.0 * (K @ q))
    W = rng.normal(0, 1 / np.sqrt(d), (8, d))
    s = a @ K

    # --- 左图：μ_W 的非线性越强，平均场越不准 ---
    alphas = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
    errs = []
    for alpha in alphas:
        mu = lambda x, al=alpha: W @ x + al * np.tanh(W @ x)
        o1 = sum(a[i] * mu(K[i]) for i in range(n))
        o2 = mu(s)
        errs.append(rel_err(o1, o2))
    print("\nμ(k) = Wk + α·tanh(Wk) 时，平均场 Σa_iμ(k_i) ≈ μ(Σa_ik_i) 的相对误差：")
    for al, e in zip(alphas, errs):
        print(f"  α = {al:4.2f}  ->  误差 = {e:.3e}")
    print("  [结论] α=0（纯线性）时误差为机器精度，非线性一出现误差立刻非零")

    # --- 右图：Σa_ik_i ≈ λq 的残差随序列长度的变化 ---
    ns = [8, 16, 32, 64, 128, 256, 512]
    residuals = []
    for nn in ns:
        acc = []
        for _ in range(60):
            Kn = rng.normal(0, 1, (nn, d))
            qn = rng.normal(0, 1, d)
            an = softmax(2.0 * (Kn @ qn))
            sn = an @ Kn
            lam = (qn @ sn) / (qn @ qn)
            acc.append(np.linalg.norm(sn - lam * qn) / (np.linalg.norm(sn) + 1e-12))
        residuals.append(np.mean(acc))
    print("\n假设 Σa_ik_i ≈ λq 的相对残差（各向同性键，60 次平均）：")
    for nn, r in zip(ns, residuals):
        print(f"  n = {nn:4d}  ->  残差 = {r:.4f}")
    print("  [结论] 残差稳定在 O(1)，并不随 n 增大而消失——垂直于 q 的分量并不小")

    # --- K=V 反例：即使最有利于该假设的场景，输出也无法由 λq 表示 ---
    cosines = []
    for _ in range(200):
        Kx = rng.normal(0, 1, (64, 16))
        Vx = Kx.copy()                       # K=V，模拟 MQA
        qx = rng.normal(0, 1, 16)
        ax = softmax(2.0 * (Kx @ qx))
        ox = ax @ Vx
        lam = (qx @ ox) / (qx @ qx)
        cos = (ox @ (lam * qx)) / (np.linalg.norm(ox) * abs(lam) * np.linalg.norm(qx) + 1e-12)
        cosines.append(cos)
    mean_cos = float(np.mean(cosines))
    print(f"\n[反例] K=V (MQA) 时，cos(Attention输出, λq) 均值 = {mean_cos:.4f}")
    print("  [结论] 输出与 λq 几乎不共线，第三步假设在 K=V 时彻底失效")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(alphas, errs, 'bo-', linewidth=2, markersize=7)
    axes[0].set_yscale('log')
    axes[0].set_xlabel(r'非线性强度 $\alpha$', fontsize=12)
    axes[0].set_ylabel('平均场相对误差', fontsize=12)
    axes[0].set_title(r'平均场仅对线性 $\mu_W$ 精确', fontsize=13)
    axes[0].grid(True, alpha=0.3)
    axes[0].annotate(r'$\alpha=0$：误差 ~ $10^{-16}$', xy=(0, max(errs[0], 1e-16)),
                     xytext=(0.9, 1e-9), fontsize=10,
                     arrowprops=dict(arrowstyle='->', color='gray'))

    axes[1].semilogx(ns, residuals, 'rs-', linewidth=2, markersize=7,
                     label=r'实测残差 $\|\Sigma a_i k_i-\lambda q\|/\|\Sigma a_i k_i\|$')
    axes[1].axhline(y=np.mean(residuals), color='gray', linestyle='--', linewidth=1.5,
                    label=f'均值 ≈ {np.mean(residuals):.2f}（不随 n 衰减）')
    axes[1].set_ylim(0, 1.1)
    axes[1].set_xlabel('序列长度 n', fontsize=12)
    axes[1].set_ylabel('相对残差', fontsize=12)
    axes[1].set_title(r'第三步假设的残差始终是 $O(1)$：并不随 n 消失', fontsize=13)
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3, which='both')

    plt.tight_layout()
    plt.savefig('fig_07_05_avgpath_meanfield.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\n[图] 已保存 fig_07_05_avgpath_meanfield.png")


# ============================================================
# 3. 线性落点：DeltaNet / MesaNet / TTT-MLP 的检索能力对比
# ============================================================

def delta_net(K, V, q, decay=0.995, eta=0.5):
    """W_t = λ W_{t-1} + η (v_t - W_{t-1}k_t) k_t^T / ||k_t||²,  o = W q"""
    d, dv = K.shape[1], V.shape[1]
    W = np.zeros((dv, d))
    for t in range(len(K)):
        k, v = K[t], V[t]
        W = decay * W + eta * np.outer(v - W @ k, k) / (k @ k)
    return W @ q


def mesa_net(K, V, q, decay=0.995, ridge=1e-8):
    """G_t=λG_{t-1}+v_tk_t^T, H_t=λH_{t-1}+k_tk_t^T, o = G H^{-1} q"""
    d, dv = K.shape[1], V.shape[1]
    G = np.zeros((dv, d))
    H = np.zeros((d, d))
    for t in range(len(K)):
        G = decay * G + np.outer(V[t], K[t])
        H = decay * H + np.outer(K[t], K[t])
    return (G @ np.linalg.solve(H + ridge * np.eye(d), q))


def ttt_mlp(K, V, q, hidden=32, inner_steps=5, lr=0.1, seed=0):
    """以 MLP 为 μ_W 的 TTT：每个 token 到达时做 inner_steps 步 SGD"""
    rng = np.random.default_rng(seed)
    d, dv = K.shape[1], V.shape[1]
    W1 = rng.normal(0, 1 / np.sqrt(d), (hidden, d))
    b1 = np.zeros(hidden)
    W2 = rng.normal(0, 1 / np.sqrt(hidden), (dv, hidden))
    b2 = np.zeros(dv)
    for t in range(len(K)):
        k, v = K[t], V[t]
        for _ in range(inner_steps):
            h = np.tanh(W1 @ k + b1)
            out = W2 @ h + b2
            g = 2.0 * (out - v) / dv
            W2 -= lr * np.outer(g, h)
            b2 -= lr * g
            gh = (W2.T @ g) * (1 - h ** 2)
            W1 -= lr * np.outer(gh, k)
            b1 -= lr * gh
    h = np.tanh(W1 @ q + b1)
    return W2 @ h + b2


def recall_experiment():
    print("\n" + "=" * 66)
    print("实验三：把 K、V 压进固定状态，代价是什么？——遗忘曲线")
    print("=" * 66)

    rng = np.random.default_rng(11)
    d, dv, n = 16, 16, 128
    trials = 15
    distances = [0, 1, 2, 4, 8, 16, 32, 64]
    methods = ['Full Attention', 'DeltaNet', 'MesaNet', 'TTT-MLP']
    curves = {m: [] for m in methods}

    for dist in distances:
        j = n - 1 - dist
        acc = {m: [] for m in methods}
        for _ in range(trials):
            K = rng.normal(0, 1, (n, d))
            K /= np.linalg.norm(K, axis=1, keepdims=True)   # 单位键，避免范数波动干扰
            V = rng.normal(0, 1, (n, dv))
            q, target = K[j], V[j]
            acc['Full Attention'].append(
                rel_err(target, standard_attention(q, K, V, scale=16.0)[0]))
            acc['DeltaNet'].append(rel_err(target, delta_net(K, V, q, decay=1.0, eta=1.0)))
            acc['MesaNet'].append(rel_err(target, mesa_net(K, V, q, decay=1.0)))
            acc['TTT-MLP'].append(rel_err(target, ttt_mlp(K, V, q)))
        for m in methods:
            curves[m].append(np.mean(acc[m]))

    print(f"\n序列长度 n={n}，查询位置距序列末尾的距离 dist（0 表示最新 token）：")
    print(f"{'dist':>6s} " + " ".join(f"{m:>16s}" for m in methods))
    for i, dist in enumerate(distances):
        print(f"{dist:>6d} " + " ".join(f"{curves[m][i]:>16.4f}" for m in methods))

    # 推理时每层需要保存的状态量
    kv_cache = 2 * d * n          # 标准 attention 的 KV Cache
    delta_state = d * dv          # DeltaNet 的 W
    mesa_state = d * dv + d * d   # MesaNet 的 G 与 H
    print(f"\n[状态量] n={n} 时标准 attention 的 KV Cache = 2·d·n = {kv_cache}；"
          f"DeltaNet = d·d_v = {delta_state}；MesaNet = d·d_v + d² = {mesa_state}")
    print(f"[状态量] MesaNet / DeltaNet = {mesa_state / delta_state:.2f} = 1 + d/d_v")
    print("[结论] 状态压缩换来常数内存，代价是远距离 pair 的检索被后续写入覆盖（遗忘）")

    # ---- 绘图 ----
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    styles = {'Full Attention': 'o-', 'DeltaNet': 's--', 'MesaNet': '^:', 'TTT-MLP': 'd-.'}
    for m in methods:
        axes[0].plot(distances, curves[m], styles[m], linewidth=2, markersize=6, label=m)
    axes[0].set_xscale('symlog', base=2)
    axes[0].set_xlabel('查询的 key 距序列末尾的距离 dist', fontsize=12)
    axes[0].set_ylabel('检索相对误差（越低越好）', fontsize=12)
    axes[0].set_title('固定状态模型必然遗忘：越早的 pair 越难取回', fontsize=13)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3, which='both')

    names = ['Full Attention\n(KV Cache)', 'DeltaNet\n(W)', 'MesaNet\n(G, H)']
    sizes = [kv_cache, delta_state, mesa_state]
    bars = axes[1].bar(names, sizes, color=['steelblue', 'coral', 'seagreen'], alpha=0.85)
    for b, v in zip(bars, sizes):
        axes[1].text(b.get_x() + b.get_width() / 2, v * 1.02, str(v),
                     ha='center', va='bottom', fontsize=10)
    axes[1].set_ylabel('单层推理时需要保存的浮点数', fontsize=12)
    axes[1].set_title(f'状态压缩的收益：常数内存（n={n}，d=d_v={d}）', fontsize=13)
    axes[1].grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_07_05_avgpath_recall.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\n[图] 已保存 fig_07_05_avgpath_recall.png")


# ============================================================
# 主函数
# ============================================================

def main():
    print("=" * 66)
    print("平均之路：从 Attention 到 TTT、DeltaNet 与 MesaNet")
    print("=" * 66)

    chain_experiment()
    meanfield_experiment()
    recall_experiment()

    print("\n" + "=" * 66)
    print("全部实验完成！")
    print("=" * 66)


if __name__ == '__main__':
    main()
