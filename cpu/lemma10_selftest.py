# -*- coding: utf-8 -*-
"""引理 10.1 蒙特卡洛自测（由 verification/verify_package.py 调用）。

验证三件事：
  A. 单调 F̂ 下，事件恒等 {r ≤ K*(τ)} = {s < τ} 对 τ>0 逐点成立（在池总体，r ≤ K_max）；
     注意 K*(τ) = min{K ∈ 𝕂 : F̂(K) ≥ τ}（s2h select_K 的覆盖赋值写法 = 取最小达标档）。
  B. 非单调 F̂ 下该恒等可破坏（反例复现，且破坏方向 = 反保守：{s<τ} 判"覆盖"但实际漏）；
  C. 网格条件与 CRC 的精确整数恒等：k = ⌈(n+1)(1−α)⌉ 时，网格允许的最大漏数 n−k
     恰等于 CRC 允许的最大整数漏数 ⌊(n+1)α⌋−1；且在池 CAL 上网格 τ̂ ≥ 次序统计量 τ̂_OS
     且相差 ≤ 1 个网格步（0.001）。该模拟只核验无并列的可达子总体，
     不证明全 CAL 理论身份，也不建立概率覆盖保证。
"""
import math
import numpy as np
import common as U
import config as C


def kstar_of(ptilde, tau):
    """K*(τ) = min 达标档索引（0..3 ↔ K=5..50），无达标回退 3。"""
    sel = 3
    for j in (0, 1, 2, 3):
        if ptilde[j] >= tau:
            return j
    return sel


def check_A(trials=20000, seed=1):
    rng = np.random.default_rng(seed)
    bad = 0
    for _ in range(trials):
        ptilde = np.maximum.accumulate(rng.random(4))   # 单调非降
        tau = rng.random() * 0.98 + 0.01
        r = int(rng.integers(1, 51))                    # 在池：1 ≤ r ≤ 50
        if r <= 5:      s = 0.0
        elif r <= 10:   s = ptilde[0]
        elif r <= 20:   s = ptilde[1]
        elif r <= 50:   s = ptilde[2]
        else:           s = ptilde[3]
        if (r <= C.KS[kstar_of(ptilde, tau)]) != (s < tau):
            bad += 1
    assert bad == 0, f"A 失败 {bad}/{trials}"
    print(f"[A] 单调下事件恒等 {{r ≤ K*}} = {{s < τ}}：{trials} 次随机试验全部通过 ✓")


def check_B():
    # v3.1 §10.5.2 反例：F̂=(0.9, 0.3, 0.9, ·) 非单调，τ=0.5 ⇒ 达标档 {5, 20, 50}，K*=5；
    # r=15 ⇒ K₋(15)=10，s=F̂(10)=0.3 < τ 判"覆盖"，但 r=15 > K*=5 实际漏覆盖（反保守破坏）。
    ptilde = np.array([0.9, 0.3, 0.9, 0.99])
    tau = 0.5
    assert kstar_of(ptilde, tau) == 0 and C.KS[0] == 5
    r = 15
    s = ptilde[1]
    assert not (r <= C.KS[kstar_of(ptilde, tau)]) and (s < tau), "反例应显示恒等被破坏"
    print("[B] 非单调反例复现：单调化是本构造的充分条件，反例不证明必要性")


def check_C(n_list=(99, 500, 1000, 3334, 12130), alphas=(0.05, 0.10, 0.15), seed=3):
    # C1: 精确整数恒等 —— 网格允许最大漏数 == CRC 允许最大整数漏数
    for n in n_list:
        for a in alphas:
            k = math.ceil((n + 1) * (1 - a))
            assert n - k == math.floor((n + 1) * a - 1), (n, a, n - k)
    print("[C1] n − ⌈(n+1)(1−α)⌉ == ⌊(n+1)α⌋ − 1（网格条件 ⟺ CRC 条件）：全部通过 ✓")

    # C2: 在池 CAL（r ≤ 50）上，网格 τ̂ 与正确分数次序统计量 τ̂_OS：方向 ≥ 且差 ≤ 1 网格步
    rng = np.random.default_rng(seed)
    for _ in range(50):
        n = int(rng.integers(500, 5000))
        P = np.maximum.accumulate(rng.random((n, 4)), axis=1)
        r = rng.integers(1, 51, size=n)                 # 全部在池
        s = U.nonconformity(P, r, np.ones(n, dtype=int))
        cov = np.column_stack([(r <= K).astype(int) for K in C.KS])
        tau_g, lvl, _ = U.tau_grid(P, cov, alpha=0.1)
        tau_os = U.tau_orderstat(s, alpha=0.1)
        assert 0 <= tau_g - tau_os <= 0.001 + 1e-9, (tau_g, tau_os)   # 理论上界=1 网格步
    print("[C2] 在池 CAL：τ̂_grid ≥ τ̂_OS 且差 ≤ 1 个网格步（0.001）×50 次模拟 ✓"
          "（断言与宣称同口径；v1 断言宽一档 0.002，2026-09-12 收紧）")

if __name__ == "__main__":
    check_A()
    check_B()
    check_C()
    print("\n自测通过：限定范围事件恒等和经验整数条件已核验；不建立全 CAL 覆盖定理。")
