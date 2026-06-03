"""
显式积分通路模块 (Integration Pathway)

核心改进: 梯形积分

============================================================================
"""

__all__ = ['IntegrationPathway']

import torch
import torch.nn as nn


class IntegrationPathway(nn.Module):
    """
    从速度积分得到位移粗估计, 再通过漂移修正网络精炼。

    数据流:
        v_pred  [B, T, 1]  ──→  梯形积分  ──→  u_integrated [B, T, 1]
                                                       │
        u_branch [B, T, 1]  ──────────────────────────┤
                                                       ↓
                                              拼接 [B, T, 2]
                                                       │
                                              漂移修正 LSTM
                                                       │
                                              correction [B, T, 1]
                                                       │
                                    α·u_integrated + (1-α)·u_branch + correction
                                                       │
                                              u_refined [B, T, 1]

    Args:
        dt:                  时间步长 [s]
        hidden_dim:          漂移修正 LSTM 的隐藏维度
        n_layers:            LSTM 层数
        dropout:             Dropout 率
        init_alpha:          初始融合系数 (sigmoid 之前的值)
    """

    def __init__(
        self,
        dt: float = 0.02,
        hidden_dim: int = 64,
        n_layers: int = 1,
        dropout: float = 0.0,
        init_alpha: float = 0.0,
    ):
        super().__init__()
        self.dt = dt
        self.hidden_dim = hidden_dim

        # =====================================================================
        # 漂移修正网络 (与 v1 完全相同)
        # =====================================================================
        self.drift_lstm = nn.LSTM(
            input_size=2,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0,
        )
        self.correction_fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        # =====================================================================
        # 自适应融合系数 (与 v1 完全相同)
        # =====================================================================
        self.raw_alpha = nn.Parameter(torch.tensor(init_alpha))

        # =====================================================================
        # 初始化
        # =====================================================================
        self._init_weights()
        self._print_info()

    def _init_weights(self):
        """让修正网络初始输出接近零"""
        nn.init.zeros_(self.correction_fc[-1].weight)
        nn.init.zeros_(self.correction_fc[-1].bias)

    def _trapezoidal_integrate(self, v: torch.Tensor) -> torch.Tensor:
        """梯形法数值积分 (v1 原版, 作为 fallback 保留)"""
        increments = (v[:, :-1, :] + v[:, 1:, :]) / 2.0 * self.dt
        zeros = torch.zeros(v.shape[0], 1, v.shape[2], device=v.device)
        increments_padded = torch.cat([zeros, increments], dim=1)
        return torch.cumsum(increments_padded, dim=1)


    def forward(
        self,
        v_pred: torch.Tensor,
        u_branch: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            v_pred:   [B, T, 1] — v_branch 预测的速度
            u_branch: [B, T, 1] — u_branch 的直接位移预测
        Returns:
            u_refined: [B, T, 1] — 融合后的位移预测
        """
        # ----- Step 1: 积分 -----
        u_integrated = self._trapezoidal_integrate(v_pred)

        # ----- Step 2: 漂移修正 -----
        combined = torch.cat([u_integrated, u_branch], dim=-1)
        lstm_out, _ = self.drift_lstm(combined)
        correction = self.correction_fc(lstm_out)

        # ----- Step 3: 自适应融合 -----
        alpha = torch.sigmoid(self.raw_alpha)
        u_refined = alpha * u_integrated + (1.0 - alpha) * u_branch + correction

        return u_refined

    def get_alpha(self) -> float:
        """返回当前的融合系数"""
        with torch.no_grad():
            return torch.sigmoid(self.raw_alpha).item()

    def get_integrated_displacement(self, v_pred: torch.Tensor) -> torch.Tensor:
        """返回纯积分结果 (用于可视化)"""
        with torch.no_grad():
            return self._integrate(v_pred)

    def _print_info(self):
        total_params = sum(p.numel() for p in self.parameters())
        init_alpha = torch.sigmoid(self.raw_alpha).item()
        print(f"\n{'='*60}")
        print(f"显式积分通路 (Integration Pathway)")
        print(f"{'='*60}")
        print(f"  时间步长 dt:          {self.dt}")
        print(f"  漂移修正 LSTM 维度:   {self.hidden_dim}")
        print(f"  初始融合系数 α:       {init_alpha:.4f}")
        print(f"    (α→1: 偏信积分; α→0: 偏信 u_branch)")
        print(f"  总参数量:             {total_params:,}")
        print(f"{'='*60}\n")
