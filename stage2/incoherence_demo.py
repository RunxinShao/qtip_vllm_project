"""推理侧 incoherence processing 的最小演示（纯 numpy，不需要 GPU）。

    uv run --no-project --with numpy python stage2/incoherence_demo.py

对应 vllm/model_executor/layers/quantization/qtip.py 的 _hadamard 和 apply。
"""
import numpy as np

rng = np.random.default_rng(0)


def sylvester(n):
    """n 是 2 的幂；除以 sqrt(n) 后是正交矩阵（H @ H.T = I）。"""
    H = np.array([[1.0]])
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H / np.sqrt(n)


print("== 1. 旋转把离群值摊平")
m, k = 8, 16
W = rng.standard_normal((m, k))
W[0, 3] = 30.0                                   # 一个离群值
SU = rng.choice([-1.0, 1.0], k) * rng.uniform(0.5, 2, k)   # 微调后不再是纯 ±1
SV = rng.choice([-1.0, 1.0], m) * rng.uniform(0.5, 2, m)
Hk, Hm = sylvester(k), sylvester(m)
# checkpoint 的约定：W = diag(SV) · Hm · W_rot · Hkᵀ · diag(SU)
W_rot = Hm.T @ np.diag(1 / SV) @ W @ np.diag(1 / SU) @ Hk
print(f"最大值 / 标准差：原始 {abs(W).max() / W.std():.1f}，旋转后 {abs(W_rot).max() / W_rot.std():.1f}")

print("== 2. 推理：五步，从不还原 W")
W_hat = np.round(W_rot * 4) / 4                  # 一个很粗的"量化"，代替 trellis
x = rng.standard_normal(k)
h = (x * SU) @ Hk                                # 第 1、2 步：qtip.py:186
z = h @ W_hat.T                                  # 第 3 步：qtip_gemm
y = (z @ Hm.T) * SV                              # 第 4、5 步：qtip.py:194-198
y_true = x @ W.T
print(f"相对误差（只来自量化）：{np.linalg.norm(y - y_true) / np.linalg.norm(y_true):.3f}")
y_exact = (((x * SU) @ Hk) @ W_rot.T @ Hm.T) * SV
print(f"不量化时和 x @ W.T 的差：{abs(y_exact - y_true).max():.1e}")

print("== 3. 维数不是 2 的幂：n = K × 2^p，H = Kmat ⊗ Hp")
K, p2 = 3, 8
Kmat = np.linalg.qr(rng.standard_normal((K, K)))[0]   # 代替 QTIP 的 K×K 因子：正交但不对称
Hp = sylvester(p2)
H = np.kron(Kmat, Hp)
v = rng.standard_normal(K * p2)


def fast(v, had):
    """qtip.py:111-112 的 numpy 版：看成 K×2^p 的表，每行做快速变换，再左乘 had。"""
    return (had @ (v.reshape(K, p2) @ Hp.T)).reshape(-1)


print(f"fast(v, Kmat)   vs v @ H.T（输出侧要的）：{abs(fast(v, Kmat) - v @ H.T).max():.1e}")
print(f"fast(v, Kmat.T) vs v @ H  （输入侧要的）：{abs(fast(v, Kmat.T) - v @ H).max():.1e}")
print(f"fast(v, Kmat)   vs v @ H  （不转置就错）：{abs(fast(v, Kmat) - v @ H).max():.1e}")
print(f"乘加次数，n=14336：稠密 {14336**2:,}，拆开 {28 * 512 * 9 + 28 * 28 * 512:,}")

print("== 4. 常数可以挪到 SU、SV 里（/32、*32）")
y32 = (((x * SU / 32) @ Hk) @ W_hat.T @ Hm.T) * (SV * 32)
print(f"和第 2 步的差：{abs(y32 - y).max():.1e}")
