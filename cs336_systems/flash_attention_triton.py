import torch
import triton
import triton.language as tl
from jaxtyping import Float
from torch import Tensor
from torch.autograd.function import FunctionCtx


@triton.jit
def flash_fwd_kernel(Q_ptr, K_ptr, V_ptr, O_ptr, L_ptr,
    stride_qb, stride_qq, stride_qd,
    stride_kb, stride_kk, stride_kd,
    stride_vb, stride_vk, stride_vd,
    stride_ob, stride_oq, stride_od,
    stride_lb, stride_lq,
    N_QUERIES, N_KEYS,
    scale,
    D: tl.constexpr,
    Q_TILE_SIZE: tl.constexpr,
    K_TILE_SIZE: tl.constexpr,
    is_causal: tl.constexpr,
    ):
    # Program indices: grid is (T_q, batch_size)
    query_tile_index = tl.program_id(0)
    batch_index = tl.program_id(1)

    # Offset each pointer with the corresponding batch index multiplied with the batch stride for each tensor
    Q_block_ptr = tl.make_block_ptr(
        Q_ptr + batch_index * stride_qb,
        shape=(N_QUERIES, D),
        strides=(stride_qq, stride_qd),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )

    # TODO: K_block_ptr, V_block_ptr  (start at key tile 0, block_shape=(K_TILE_SIZE, D))
    K_block_ptr = tl.make_block_ptr(
        K_ptr + batch_index * stride_kb,
        shape=(N_KEYS, D),
        strides=(stride_kk, stride_kd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )

    V_block_ptr = tl.make_block_ptr(
        V_ptr + batch_index * stride_vb,
        shape=(N_KEYS, D),
        strides=(stride_vk, stride_vd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )

    # TODO: O_block_ptr (same query tile as Q)
    O_block_ptr = tl.make_block_ptr(
        O_ptr + batch_index * stride_ob,
        shape=(N_QUERIES, D),
        strides=(stride_oq, stride_od),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )
    # TODO: L_block_ptr               (1D: shape=(N_QUERIES,), block_shape=(Q_TILE_SIZE,))
    L_block_ptr = tl.make_block_ptr(
            L_ptr + batch_index * stride_lb,
            shape=(N_QUERIES, ),
            strides=(stride_lq, ),
            offsets=(query_tile_index * Q_TILE_SIZE, ),
            block_shape=(Q_TILE_SIZE, ),
            order=(0,)
        )

    # TODO: load Q_i
    Q_i = tl.load(Q_block_ptr)

    # TODO: on-chip running state, all tl.float32
    #   O_i: (Q_TILE_SIZE, D), l_i: (Q_TILE_SIZE,), m_i: (Q_TILE_SIZE,)
    O_i = tl.zeros((Q_TILE_SIZE, D), dtype=tl.float32)
    l_i = tl.zeros((Q_TILE_SIZE,), dtype=tl.float32)
    m_i = tl.full((Q_TILE_SIZE,), float("-inf"), dtype=tl.float32)

    # Single loop over key tiles j = 0 .. T_k - 1
    for j in range(tl.cdiv(N_KEYS, K_TILE_SIZE)):
        # TODO: load K_j, V_j
        K_j, V_j = tl.load(K_block_ptr), tl.load(V_block_ptr)
        # TODO: S_ij = Q_i @ K_j^T * scale
        S_ij = tl.dot(Q_i, tl.trans(K_j)) * scale
        if is_causal:
            # Global positions of this tile's queries (rows) and keys (columns)
            q_idx = query_tile_index * Q_TILE_SIZE + tl.arange(0, Q_TILE_SIZE)
            k_idx = j * K_TILE_SIZE + tl.arange(0, K_TILE_SIZE)
            # A query may attend to keys at or before its own position; -1e6 (not -inf) avoids NaN
            S_ij = S_ij + tl.where(q_idx[:, None] >= k_idx[None, :], 0.0, -1e6)
        # TODO: update m_i, compute P_ij, correction, l_i
        m_new = tl.maximum(m_i, tl.max(S_ij, axis=1))
        P_ij = tl.exp(S_ij - m_new[:, None])
        correction = tl.exp(m_i - m_new)
        l_i = correction * l_i + tl.sum(P_ij, axis=1)
        
        # TODO: O_i = correction * O_i + P_ij @ V_j  (cast P_ij to V_j's dtype; use tl.dot(..., acc=...))
        O_i = tl.dot(P_ij.to(V_j.dtype), V_j, acc=correction[:, None] * O_i)
        m_i = m_new
        # TODO: advance K_block_ptr and V_block_ptr by (K_TILE_SIZE, 0)
        K_block_ptr = tl.advance(K_block_ptr, (K_TILE_SIZE, 0))
        V_block_ptr = tl.advance(V_block_ptr, (K_TILE_SIZE, 0))

    # TODO: normalize O_i by l_i, compute L_i = m_i + log(l_i)
    O_i  = O_i / l_i[:, None]
    L_i = m_i + tl.log(l_i)
    # TODO: store O_i (cast to O_block_ptr.type.element_ty) and L_i
    tl.store(O_block_ptr, O_i)
    tl.store(L_block_ptr, L_i)


@triton.jit
def flash_bwd_dq_kernel(Q_ptr, K_ptr, V_ptr, O_ptr, dO_ptr, L_ptr, dQ_ptr,
    stride_qb, stride_qq, stride_qd,
    stride_kb, stride_kk, stride_kd,
    stride_vb, stride_vk, stride_vd,
    stride_ob, stride_oq, stride_od,
    stride_dob, stride_doq, stride_dod,
    stride_lb, stride_lq,
    stride_dqb, stride_dqq, stride_dqd,
    N_QUERIES, N_KEYS,
    scale,
    D: tl.constexpr,
    Q_TILE_SIZE: tl.constexpr,
    K_TILE_SIZE: tl.constexpr,
    is_causal: tl.constexpr,
    ):
    # Program indices: grid is (T_q, batch_size). Each program owns one query tile of dQ.

    # TODO: block pointers for the current query tile: Q, O, dO, dQ, L
    # TODO: block pointers for key tile 0: K, V

    # TODO: load Q_i, O_i, dO_i, L_i
    # TODO: D_i: (Q_TILE_SIZE,)

    # TODO: on-chip running state: dQ_i: (Q_TILE_SIZE, D)

    # Single loop over key tiles j = 0 .. T_k - 1
    #     TODO: load K_j, V_j
    #     TODO: S_ij: (Q_TILE_SIZE, K_TILE_SIZE), with the same causal mask as forward
    #     TODO: P_ij: (Q_TILE_SIZE, K_TILE_SIZE)
    #     TODO: dP_ij: (Q_TILE_SIZE, K_TILE_SIZE)
    #     TODO: dS_ij: (Q_TILE_SIZE, K_TILE_SIZE)
    #     TODO: accumulate into dQ_i
    #     TODO: advance K_block_ptr and V_block_ptr

    # TODO: store dQ_i
    pass


@triton.jit
def flash_bwd_dk_dv_kernel(Q_ptr, K_ptr, V_ptr, O_ptr, dO_ptr, L_ptr, dK_ptr, dV_ptr,
    stride_qb, stride_qq, stride_qd,
    stride_kb, stride_kk, stride_kd,
    stride_vb, stride_vk, stride_vd,
    stride_ob, stride_oq, stride_od,
    stride_dob, stride_doq, stride_dod,
    stride_lb, stride_lq,
    stride_dkb, stride_dkk, stride_dkd,
    stride_dvb, stride_dvk, stride_dvd,
    N_QUERIES, N_KEYS,
    scale,
    D: tl.constexpr,
    Q_TILE_SIZE: tl.constexpr,
    K_TILE_SIZE: tl.constexpr,
    is_causal: tl.constexpr,
    ):
    # Program indices: grid is (T_k, batch_size). Each program owns one key tile of dK and dV.

    # TODO: block pointers for the current key tile: K, V, dK, dV
    # TODO: block pointers for query tile 0: Q, O, dO, L

    # TODO: load K_j, V_j

    # TODO: on-chip running state: dK_j, dV_j: (K_TILE_SIZE, D)

    # Single loop over query tiles i = 0 .. T_q - 1
    #     TODO: load Q_i, O_i, dO_i, L_i
    #     TODO: D_i: (Q_TILE_SIZE,)
    #     TODO: S_ij: (Q_TILE_SIZE, K_TILE_SIZE), with the same causal mask as forward
    #     TODO: P_ij: (Q_TILE_SIZE, K_TILE_SIZE)
    #     TODO: accumulate into dV_j
    #     TODO: dP_ij: (Q_TILE_SIZE, K_TILE_SIZE)
    #     TODO: dS_ij: (Q_TILE_SIZE, K_TILE_SIZE)
    #     TODO: accumulate into dK_j
    #     TODO: advance Q, O, dO, and L block pointers

    # TODO: store dK_j and dV_j
    pass


class FlashAttentionTriton(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: FunctionCtx,
        Q: Float[Tensor, " batch queries d"],
        K: Float[Tensor, " batch keys d"],
        V: Float[Tensor, " batch keys d"],
        is_causal: bool = False,
    ) -> Float[Tensor, " batch queries d"]:
        # The kernel indexes memory through strides, but make inputs contiguous to keep loads coalesced
        Q, K, V = Q.contiguous(), K.contiguous(), V.contiguous()

        batch_size, N_q, d = Q.shape
        N_k = K.shape[-2]
        Q_TILE_SIZE = 16
        K_TILE_SIZE = 16
        T_q = triton.cdiv(N_q, Q_TILE_SIZE)
        scale = 1.0 / (d**0.5)

        # Outputs live in GPU global memory; the kernel writes one query tile of each per program
        O = torch.empty_like(Q)
        L = torch.empty((batch_size, N_q), device=Q.device, dtype=torch.float32)

        # One program per (query tile, batch element)
        flash_fwd_kernel[(T_q, batch_size)](
            Q, K, V,
            O, L,
            Q.stride(0), Q.stride(1), Q.stride(2),
            K.stride(0), K.stride(1), K.stride(2),
            V.stride(0), V.stride(1), V.stride(2),
            O.stride(0), O.stride(1), O.stride(2),
            L.stride(0), L.stride(1),
            N_q, N_k,
            scale,
            D=d,
            Q_TILE_SIZE=Q_TILE_SIZE,
            K_TILE_SIZE=K_TILE_SIZE,
            is_causal=is_causal,
        )

        ctx.save_for_backward(Q, K, V, O, L)
        ctx.is_causal = is_causal
        return O

    @staticmethod
    def backward(ctx: FunctionCtx, dO: Float[Tensor, " batch queries d"]):
        Q, K, V, O, L = ctx.saved_tensors
        is_causal = ctx.is_causal

        # TODO: make dO contiguous
        # TODO: read batch_size, N_q, N_k, d from the shapes; set tile sizes, T_q, T_k, scale (match forward)

        # TODO: allocate dQ, dK, dV

        # TODO: launch flash_bwd_dq_kernel on grid (T_q, batch_size)
        # TODO: launch flash_bwd_dk_dv_kernel on grid (T_k, batch_size)

        # TODO: return dQ, dK, dV, None  (one entry per forward input; is_causal gets None)
        raise NotImplementedError
