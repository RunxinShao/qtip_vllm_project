"""Plain-PyTorch reference for the QTIP HYB format (L=16, V=2, 9-bit tlut, 16x16 tiles).

Written from the format description, independent of the official GPL code. It is
slow and only used as a readable specification and as the oracle for the Triton
kernels.

Storage of one quantized linear layer (out=m, in=k, K bits per weight):
  trellis  int16 [(m/16)*(k/16), 16K]  bitstreams of the 16x16 tiles, interleaved
                                        in pairs of tiles for the official kernel
  SU       [k]    input-side signs/scales
  SV       [m]    output-side signs/scales
  tlut     [512, 2] trainable codebook
"""
import torch

L = 16          # trellis state bits
V = 2           # weights decoded per state
TILE = 16       # tile side
STATES = TILE * TILE // V   # 128 states per tile


def repack(trellis: torch.Tensor, m: int, k: int, K: int) -> torch.Tensor:
    """Undo the kernel interleaving: return [m/16, k/16, 16K] int16 words per tile,
    holding each tile's bitstream MSB-first."""
    b = trellis.contiguous().view(torch.uint8).view(m // 32, k // 32, 32, 2, 2, K)
    b = b.permute(0, 4, 1, 3, 2, 5).flip(-1)
    b = b.reshape(m // TILE, k // TILE, TILE * K, 2).flip(-1).contiguous()
    return b.view(torch.int16).squeeze(-1)


def states(words: torch.Tensor, K: int) -> torch.Tensor:
    """16-bit trellis state of every step: the cyclic bit window starting at bit
    t*K*V of the tile bitstream. Returns int64 [..., 128]."""
    w = words.to(torch.int64) & 0xFFFF
    win = (w << 16) | torch.roll(w, -1, dims=-1)
    pos = torch.arange(STATES, device=words.device) * (K * V)
    return (win[..., pos // 16] >> (16 - pos % 16)) & 0xFFFF


def codebook(tlut: torch.Tensor) -> torch.Tensor:
    """HYB code: hash the state, use 9 bits to index tlut and one bit as the sign
    of the first coordinate. Returns [2^16, 2] in tlut's dtype."""
    s = torch.arange(1 << L, device=tlut.device, dtype=torch.int64)
    h = (s * (s + 1)) & 0xFFFFFFFF
    vals = tlut[(h >> 6) & 511].clone()
    vals[:, 0] *= (1 - 2 * ((h >> 15) & 1)).to(vals.dtype)
    return vals


def state_positions(device) -> tuple[torch.Tensor, torch.Tensor]:
    """Row and first column inside the tile of the two weights of state t
    (the m16n8k16 tensor-core fragment order used by the official kernel)."""
    t = torch.arange(STATES, device=device)
    row = (t % 2) * 8 + t // 16
    col = ((t // 2) % 2) * 8 + ((t // 4) % 4) * 2
    return row, col


def dequantize(trellis, tlut, m: int, k: int, K: int) -> torch.Tensor:
    """Decoded weight Ŵ [m, k] (before the Hadamard transforms), dtype of tlut."""
    vals = codebook(tlut)[states(repack(trellis, m, k, K), K)]   # [m/16,k/16,128,2]
    row, col = state_positions(trellis.device)
    tiles = vals.new_empty(m // TILE, k // TILE, TILE, TILE)
    tiles[..., row, col] = vals[..., 0]
    tiles[..., row, col + 1] = vals[..., 1]
    return tiles.permute(0, 2, 1, 3).reshape(m, k)


def hadamard(x: torch.Tensor, had_k: torch.Tensor | None) -> torch.Tensor:
    """Orthonormal Hadamard transform along the last dim, size n = K * 2^p:
    a Sylvester transform on each 2^p block, then mixing the K blocks with had_k."""
    n = x.shape[-1]
    kk = 1 if had_k is None else had_k.shape[0]
    y = x.reshape(-1, kk, n // kk)
    h = 1
    while h < n // kk:
        y = y.view(*y.shape[:2], -1, 2, h)
        y = torch.stack((y[..., 0, :] + y[..., 1, :], y[..., 0, :] - y[..., 1, :]), -2)
        h *= 2
    y = y.reshape(-1, kk, n // kk)
    if had_k is not None:
        y = had_k.to(y.dtype) @ y
    return (y / n**0.5).reshape(x.shape)


def linear(x, trellis, SU, SV, tlut, K: int, had_in=None, had_out=None):
    """y = x Wᵀ for one QTIP layer, following the official numerics:
    fp32 transforms, fp16 weights and GEMM, the /32 *32 range scaling."""
    m, k = SV.numel(), SU.numel()
    W = dequantize(trellis, tlut.to(torch.float16), m, k, K)
    h = hadamard(x.float() * SU.float(), None if had_in is None else had_in.T) / 32
    y = (h.half() @ W.T).float()
    y = hadamard(y, had_out) * (SV.float() * 32)
    return y.to(x.dtype)
