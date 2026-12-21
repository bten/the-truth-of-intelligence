# -*- coding: utf-8 -*-
"""
旋转 Muon（MuonR）：用瞬时重参 + 双旋转保持矩阵奇异值分布不变

对照实验：
  1. MuonR 的奇异值谱在训练中保持不变；
  2. 常规 Muon 的奇异值/谱范数会漂移；
  3. MuonR 的一阶近似与精确更新一致；
  4. 从 Muon 切换到 MuonR 时的学习率对齐因子。

运行：python ch06_muonr_double_rotation.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']


def msign(X):
    """矩阵符号函数：U V^T。"""
    U, _, Vt = np.linalg.svd(X, full_matrices=False)
    return U @ Vt


def skew(X):
    return 0.5 * (X - X.T)


def orth_update(W, G, eta):
    """正交流形上的最速下降（满秩情形）：W <- W (I - eta O)/sqrt(1+eta^2)。"""
    O = msign(skew(W.T @ G))
    return W @ (np.eye(W.shape[0]) - eta * O) / np.sqrt(1.0 + eta ** 2)


def muon_step(W, G, eta):
    return W - eta * msign(G)


def muonr_step(W, L, R, G, eta):
    """瞬时重参下的双旋转一步：冻结 W，只更新 L、R。"""
    OL = msign(skew(G @ W.T))
    OR = msign(skew(W.T @ G))
    L = L @ (np.eye(L.shape[0]) - eta * OL) / np.sqrt(1.0 + eta ** 2)
    R = R @ (np.eye(R.shape[0]) - eta * OR) / np.sqrt(1.0 + eta ** 2)
    return L @ W @ R, L, R


def main():
    rng = np.random.default_rng(0)
    n = 16
    W0 = rng.normal(size=(n, n)) / np.sqrt(n)
    T, eta = 80, 0.08
    # 固定一组“动量”方向，观察纯几何效应
    G = rng.normal(size=(n, n))
    G /= np.linalg.norm(G)

    # ---------- Muon ----------
    Wm = W0.copy()
    sv_m, fro_m, spec_m = [], [], []
    for _ in range(T):
        Wm = muon_step(Wm, G, eta)
        s = np.linalg.svd(Wm, compute_uv=False)
        sv_m.append(s)
        fro_m.append(np.linalg.norm(Wm))
        spec_m.append(s[0])

    # ---------- MuonR ----------
    L = np.eye(n)
    R = np.eye(n)
    Wr = W0.copy()
    sv_r, fro_r, spec_r = [], [], []
    for _ in range(T):
        Wr, L, R = muonr_step(W0, L, R, G, eta)
        s = np.linalg.svd(Wr, compute_uv=False)
        sv_r.append(s)
        fro_r.append(np.linalg.norm(Wr))
        spec_r.append(s[0])

    # ---------- 一阶近似与学习率对齐 ----------
    OL = msign(skew(G @ W0.T))
    OR = msign(skew(W0.T @ G))
    W_exact = (np.eye(n) - eta * OL) @ W0 @ (np.eye(n) - eta * OR)
    W_first = W0 - eta * (OL @ W0 + W0 @ OR)
    rel_err = np.linalg.norm(W_exact - W_first) / np.linalg.norm(W_exact - W0)

    # Muon 一步的更新量 F 范数 vs MuonR 一步
    d_muon = np.linalg.norm(eta * msign(G))
    d_muonr = np.linalg.norm(W_exact - W0)
    factor_theory = np.sqrt(min(n, n)) / (2 * np.linalg.norm(W0))
    factor_emp = d_muon / d_muonr

    # ---------- 可视化 ----------
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    s0 = np.linalg.svd(W0, compute_uv=False)
    ax = axes[0, 0]
    ax.plot(s0, 'k--', label='初始奇异值')
    ax.plot(sv_m[-1], 'o-', ms=3, label='Muon 80 步后')
    ax.plot(sv_r[-1], 's-', ms=3, label='MuonR 80 步后')
    ax.set_title('奇异值谱：MuonR 严格保持初始谱')
    ax.set_xlabel('奇异值序号'); ax.set_ylabel('奇异值'); ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.plot(fro_m, label='Muon Frobenius 范数')
    ax.plot(fro_r, label='MuonR Frobenius 范数')
    ax.set_title('F 范数漂移')
    ax.set_xlabel('步数'); ax.set_ylabel(r'$\|W\|_F$'); ax.legend(fontsize=8)

    ax = axes[1, 0]
    ax.plot(spec_m, label='Muon 谱范数')
    ax.plot(spec_r, label='MuonR 谱范数')
    ax.set_title('谱范数漂移')
    ax.set_xlabel('步数'); ax.set_ylabel(r'$\sigma_{\max}(W)$'); ax.legend(fontsize=8)

    ax = axes[1, 1]
    ax.axis('off')
    txt = (
        "数值验证\n"
        "----------------------------------------\n"
        f"MuonR 奇异值最大相对漂移: "
        f"{np.max(np.abs(sv_r - s0) / s0):.2e}\n"
        f"Muon  谱范数变化倍数: {spec_m[-1] / spec_m[0]:.3f}\n"
        f"MuonR 谱范数变化倍数: {spec_r[-1] / spec_r[0]:.3f}\n\n"
        "一阶近似 ΔW ≈ -η(O_L W + W O_R)\n"
        f"相对误差: {rel_err:.3e}\n\n"
        "Muon -> MuonR 学习率对齐\n"
        f"理论因子 √min(n,m)/(2||W||_F) = {factor_theory:.3f}\n"
        f"实测 ||ΔW_Muon||_F / ||ΔW_MuonR||_F = {factor_emp:.3f}"
    )
    ax.text(0.02, 0.95, txt, va='top', fontsize=10)

    plt.tight_layout()
    plt.savefig('fig_05_06_muonr_spectrum.png', dpi=150)
    print(f"MuonR 奇异值最大相对漂移: {np.max(np.abs(sv_r - s0) / s0):.2e}")
    print(f"Muon 谱范数变化倍数: {spec_m[-1] / spec_m[0]:.3f}")
    print(f"一阶近似相对误差: {rel_err:.3e}")
    print(f"学习率对齐：理论 {factor_theory:.3f}，实测 {factor_emp:.3f}")
    print('已保存 fig_05_06_muonr_spectrum.png')


if __name__ == '__main__':
    main()
