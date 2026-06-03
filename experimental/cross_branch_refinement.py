"""
跨分支精炼模块 (Cross-Branch Refinement) — RoPE 版本

============================================================================
设计思想 (方案 C)
============================================================================

核心问题:
    位移是速度的时间积分, 精确预测位移需要理解速度在整个时间轴上的
    全局结构。然而三个 OutputBranch 各自独立运行, v_branch 学到的
    速度信息无法流向 u_branch。

方案 C 的做法:
    在 u_branch 输出之后, 引入交叉注意力层:
    - Query: u_branch 的初步预测 (每个时刻的位移)
    - Key/Value: v_branch 的预测 (每个时刻的速度)

============================================================================
2026.3.15 改动: 统一使用 RoPE
============================================================================

原版使用固定正弦位置编码 (sinusoidal PE), 与项目其他模块不统一。
现改为使用 tools.py 中的 RotaryPositionEmbedding (RoPE):
  - RoPE 通过旋转向量来编码位置信息, 内积自然包含相对位置
  - 与 GlobalHead 中 _SelfAttention 使用的 RoPE 一致
  - 不需要额外的加性位置编码, 位置信息融入 Q/K 的旋转中

实现方式:
  由于 PyTorch 内置的 TransformerDecoderLayer 不支持 RoPE,
  本模块自定义了 RoPECrossAttentionLayer, 在自注意力和交叉
  注意力中均使用 RoPE。

============================================================================
"""

__all__ = ['CrossBranchRefinement']

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional

from utils.tools import RotaryPositionEmbedding


# =============================================================================
# 自定义多头注意力 (支持 RoPE)
# =============================================================================

class RoPEMultiHeadAttention(nn.Module):
    """
    支持 RoPE 的多头注意力

    Args:
        d_model:     模型维度
        n_heads:     注意力头数
        dropout:     注意力 dropout
        is_cross:    是否是交叉注意力 (True: Q≠KV, False: Q=K=V)
        max_seq_len: RoPE 最大序列长度
        causal:      是否使用因果掩码
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
        is_cross: bool = False,
        max_seq_len: int = 2000,
        causal: bool = False,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.is_cross = is_cross
        self.causal = causal

        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.attn_dropout = nn.Dropout(dropout)

        # RoPE (Q 和 K 都应用旋转)
        self.rope = RotaryPositionEmbedding(
            d_model=self.head_dim,
            max_seq_len=max_seq_len,
        )

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            query: [B, T_q, d_model]
            key:   [B, T_k, d_model]
            value: [B, T_k, d_model]
        Returns:
            output: [B, T_q, d_model]
        """
        B, T_q, _ = query.shape
        T_k = key.shape[1]

        # 投影并 reshape 为多头: [B, n_heads, T, head_dim]
        q = self.W_Q(query).view(B, T_q, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.W_K(key).view(B, T_k, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.W_V(value).view(B, T_k, self.n_heads, self.head_dim).transpose(1, 2)

        # 应用 RoPE 到 Q 和 K
        q, k = self.rope(q, k, seq_len=max(T_q, T_k))

        # 缩放点积注意力
        scale = self.head_dim ** -0.5
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * scale  # [B, H, T_q, T_k]

        # 因果掩码 (可选)
        if self.causal:
            causal_mask = torch.triu(
                torch.ones(T_q, T_k, device=query.device, dtype=torch.bool),
                diagonal=1,
            )
            attn_scores = attn_scores.masked_fill(causal_mask, float('-inf'))

        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        # 加权聚合
        output = torch.matmul(attn_weights, v)  # [B, H, T_q, head_dim]
        output = output.transpose(1, 2).contiguous().view(B, T_q, self.d_model)
        output = self.out_proj(output)

        return output


# =============================================================================
# 自定义 Decoder 层 (自注意力 + 交叉注意力, 均使用 RoPE)
# =============================================================================

class RoPECrossAttentionLayer(nn.Module):
    """
    单层 Decoder: 自注意力 + 交叉注意力 + FFN, 全部使用 RoPE

    Pre-Norm 结构:
        x → LN → SelfAttn(RoPE) → +x → LN → CrossAttn(RoPE) → +x → LN → FFN → +x

    Args:
        d_model:     模型维度
        n_heads:     注意力头数
        d_ff:        FFN 中间维度
        dropout:     Dropout 率
        causal:      自注意力是否使用因果掩码
        max_seq_len: RoPE 最大序列长度
    """

    def __init__(
        self,
        d_model: int = 64,
        n_heads: int = 4,
        d_ff: Optional[int] = None,
        dropout: float = 0.1,
        causal: bool = False,
        max_seq_len: int = 2000,
    ):
        super().__init__()
        if d_ff is None:
            d_ff = d_model * 2

        # 自注意力 (Q=K=V 来自 u)
        self.self_attn = RoPEMultiHeadAttention(
            d_model=d_model, n_heads=n_heads,
            dropout=dropout, is_cross=False,
            max_seq_len=max_seq_len, causal=causal,
        )
        self.norm1 = nn.LayerNorm(d_model)

        # 交叉注意力 (Q 来自 u, K/V 来自 v)
        self.cross_attn = RoPEMultiHeadAttention(
            d_model=d_model, n_heads=n_heads,
            dropout=dropout, is_cross=True,
            max_seq_len=max_seq_len, causal=False,  # 交叉注意力不加因果掩码
        )
        self.norm2 = nn.LayerNorm(d_model)

        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.norm3 = nn.LayerNorm(d_model)

    def forward(self, u_emb: torch.Tensor, v_emb: torch.Tensor) -> torch.Tensor:
        """
        Args:
            u_emb: [B, T, d_model] — 位移嵌入 (tgt)
            v_emb: [B, T, d_model] — 速度嵌入 (memory)
        Returns:
            u_refined: [B, T, d_model]
        """
        # Pre-Norm 自注意力
        u_normed = self.norm1(u_emb)
        u_emb = u_emb + self.self_attn(u_normed, u_normed, u_normed)

        # Pre-Norm 交叉注意力
        u_normed = self.norm2(u_emb)
        u_emb = u_emb + self.cross_attn(u_normed, v_emb, v_emb)

        # Pre-Norm FFN
        u_normed = self.norm3(u_emb)
        u_emb = u_emb + self.ffn(u_normed)

        return u_emb


# =============================================================================
# CrossBranchRefinement (主模块)
# =============================================================================

class CrossBranchRefinement(nn.Module):
    """
    跨分支精炼: 用速度信息通过 RoPE 交叉注意力来增强位移预测

    数据流:
        u_raw  [B, T, 1] → Linear → u_emb [B, T, d_model]  ← Query
        v_pred [B, T, 1] → Linear → v_emb [B, T, d_model]  ← Key, Value
                                          │
                               RoPECrossAttentionLayer × N
                                          │
                               Linear → correction [B, T, 1]
                                          │
                           u_refined = u_raw + correction

    Args:
        d_model:     投影维度
        n_heads:     注意力头数
        n_layers:    Decoder 层数
        d_ff:        FFN 中间维度 (默认 2*d_model)
        dropout:     Dropout 率
        causal:      自注意力是否使用因果掩码 (默认 False)
        max_seq_len: RoPE 最大序列长度
    """

    def __init__(
        self,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 1,
        d_ff: Optional[int] = None,
        dropout: float = 0.1,
        causal: bool = False,
        max_seq_len: int = 2000,
    ):
        super().__init__()
        self.d_model = d_model
        self.causal = causal

        if d_ff is None:
            d_ff = d_model * 2

        # =====================================================================
        # 输入投影: 1 → d_model
        # =====================================================================
        self.u_proj = nn.Linear(1, d_model)
        self.v_proj = nn.Linear(1, d_model)

        # =====================================================================
        # RoPE Decoder 层 (替代原有的 TransformerDecoder + sinusoidal PE)
        # =====================================================================
        self.decoder_layers = nn.ModuleList([
            RoPECrossAttentionLayer(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
                dropout=dropout,
                causal=causal,
                max_seq_len=max_seq_len,
            )
            for _ in range(n_layers)
        ])

        # =====================================================================
        # 输出投影: d_model → 1 (修正量)
        # =====================================================================
        self.output_proj = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

        # 初始化: 让初始修正量接近零
        nn.init.zeros_(self.output_proj[-1].weight)
        nn.init.zeros_(self.output_proj[-1].bias)

        # 可学习的缩放因子
        self.output_scale = nn.Parameter(torch.tensor(0.5))

        self._print_info()

    def forward(
        self,
        u_raw: torch.Tensor,
        v_pred: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            u_raw:  [B, T, 1] — u_branch 的初步位移预测
            v_pred: [B, T, 1] — v_branch 的速度预测
        Returns:
            u_refined: [B, T, 1] — 交叉注意力精炼后的位移预测
        """
        # ----- 投影 (不再加位置编码, RoPE 在注意力内部处理) -----
        u_emb = self.u_proj(u_raw)    # [B, T, d_model]
        v_emb = self.v_proj(v_pred)   # [B, T, d_model]

        # ----- 逐层 Decoder -----
        for layer in self.decoder_layers:
            u_emb = layer(u_emb, v_emb)

        # ----- 输出修正量 -----
        correction = self.output_proj(u_emb)  # [B, T, 1]
        correction = correction * self.output_scale

        # ----- 残差连接 -----
        u_refined = u_raw + correction

        return u_refined

    def get_cross_attention_weights(
        self,
        u_raw: torch.Tensor,
        v_pred: torch.Tensor,
    ) -> torch.Tensor:
        """
        返回第一层交叉注意力权重矩阵 (近似), 用于可视化分析。

        Returns:
            attn_weights: [B, T_u, T_v]
        """
        with torch.no_grad():
            B, T, _ = u_raw.shape
            u_emb = self.u_proj(u_raw)
            v_emb = self.v_proj(v_pred)

            # 用第一层交叉注意力的 Q/K 近似计算
            layer0 = self.decoder_layers[0]
            cross_attn = layer0.cross_attn

            q = cross_attn.W_Q(u_emb).view(B, T, cross_attn.n_heads, cross_attn.head_dim).transpose(1, 2)
            k = cross_attn.W_K(v_emb).view(B, T, cross_attn.n_heads, cross_attn.head_dim).transpose(1, 2)
            q, k = cross_attn.rope(q, k, seq_len=T)

            scale = cross_attn.head_dim ** -0.5
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            attn_weights = F.softmax(scores, dim=-1)

            # 平均所有头
            return attn_weights.mean(dim=1)  # [B, T, T]

    def _print_info(self):
        total_params = sum(p.numel() for p in self.parameters())
        print(f"\n{'='*60}")
        print(f"跨分支精炼 (Cross-Branch Refinement) — RoPE 版本")
        print(f"{'='*60}")
        print(f"  注意力维度 d_model:   {self.d_model}")
        print(f"  Decoder 层数:         {len(self.decoder_layers)}")
        print(f"  因果掩码:             {self.causal}")
        print(f"  位置编码:             RoPE (旋转位置编码)")
        print(f"  总参数量:             {total_params:,}")
        print(f"{'='*60}\n")
