import torch
from jaxtyping import Float
from torch import Tensor
from torch.autograd.function import FunctionCtx


class FlashAttentionPytorch(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: FunctionCtx,
        Q: Float[Tensor, " ... queries d"],
        K: Float[Tensor, " ... keys d"],
        V: Float[Tensor, " ... keys d"],
        is_causal: bool = False,
    ) -> Float[Tensor, " ... queries d"]:
        # Step 1: split Q into T_q tiles of B_q rows, and K, V into T_k tiles of B_k rows
        N_q = Q.shape[-2]
        N_k = K.shape[-2]
        B_q = 16
        B_k = 16
        T_q = N_q // B_q  # N is a power of 2 >= 16, so this divides evenly
        T_k = N_k // B_k
        d = Q.shape[-1]
        scale = 1.0 / (d**0.5)

        # Full outputs: O (..., N_q, d) and the logsumexp L (..., N_q), saved for backward
        O = torch.empty_like(Q)
        L = torch.empty(Q.shape[:-1], device=Q.device, dtype=torch.float32)

        for i in range(T_q):
            Q_i = Q[..., i * B_q : (i + 1) * B_q, :]  # (..., B_q, d)

            # Step 2: running state for this query tile
            #   O_i: unnormalized output accumulator
            #   l_i: running softmax denominator (sum of exp)
            #   m_i: running row-wise max of the scores
            O_i = torch.zeros(*Q_i.shape, device=Q.device, dtype=torch.float32)  # (..., B_q, d)
            l_i = torch.zeros(Q_i.shape[:-1], device=Q.device, dtype=torch.float32)  # (..., B_q)
            m_i = torch.full(Q_i.shape[:-1], float("-inf"), device=Q.device, dtype=torch.float32)  # (..., B_q)

            for j in range(T_k):
                K_j = K[..., j * B_k : (j + 1) * B_k, :]  # (..., B_k, d)
                V_j = V[..., j * B_k : (j + 1) * B_k, :]  # (..., B_k, d)

                # Step 3: tile of pre-softmax scores
                S_ij = Q_i @ K_j.transpose(-1, -2) * scale  # (..., B_q, B_k)

                if is_causal:
                    q_idx = torch.arange(i * B_q, (i + 1) * B_q, device=Q.device)[:, None]
                    k_idx = torch.arange(j * B_k, (j + 1) * B_k, device=Q.device)[None, :]
                    # avoids NaN
                    S_ij = torch.where(q_idx >= k_idx, S_ij, -1e6)

                # Step 4: update running max, then rescale the old state to the new max
                m_new = torch.maximum(m_i, S_ij.max(dim=-1).values)  # (..., B_q)
                P_ij = torch.exp(S_ij - m_new[..., None])  # (..., B_q, B_k), unnormalized
                correction = torch.exp(m_i - m_new)  # (..., B_q), exp(-inf) = 0 on the first tile

                l_i = correction * l_i + P_ij.sum(dim=-1)
                O_i = correction[..., None] * O_i + P_ij @ V_j.to(torch.float32)
                m_i = m_new

            # Finalize: normalize by the denominator, and L_i = m_i + log(l_i) = logsumexp of the row
            O[..., i * B_q : (i + 1) * B_q, :] = (O_i / l_i[..., None]).to(Q.dtype)
            L[..., i * B_q : (i + 1) * B_q] = m_i + torch.log(l_i)

        ctx.save_for_backward(Q, K, V, O, L)
        ctx.is_causal = is_causal
        return O

    @staticmethod
    def backward(ctx: FunctionCtx, dO: Float[Tensor, " ... queries d"]):
        raise NotImplementedError
