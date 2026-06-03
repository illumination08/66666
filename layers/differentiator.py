from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class LearnableDifferentiator(nn.Module):
    """Finite-difference differentiator with optional learnable kernel."""

    FD_COEFFICIENTS = {
        3: (-0.5, 0.0, 0.5),
        5: (1 / 12, -2 / 3, 0.0, 2 / 3, -1 / 12),
        7: (-1 / 60, 3 / 20, -3 / 4, 0.0, 3 / 4, -3 / 20, 1 / 60),
        9: (1 / 280, -4 / 105, 1 / 5, -4 / 5, 0.0, 4 / 5, -1 / 5, 4 / 105, -1 / 280),
    }

    def __init__(
        self,
        kernel_size: int = 5,
        dt: float = 0.02,
        learnable: bool = False,
        init_order: Optional[int] = None,
        regularize_antisymmetry: bool = True,
    ):
        super().__init__()
        del init_order
        assert kernel_size % 2 == 1, 'kernel_size must be odd'
        assert kernel_size in self.FD_COEFFICIENTS, (
            f'supported kernel_size values: {list(self.FD_COEFFICIENTS.keys())}'
        )

        self.kernel_size = kernel_size
        self.dt = float(dt)
        self.learnable = bool(learnable)
        self.regularize_antisymmetry = bool(regularize_antisymmetry)

        init_kernel = torch.tensor(
            self.FD_COEFFICIENTS[kernel_size],
            dtype=torch.get_default_dtype(),
        ).view(1, 1, -1)

        if self.learnable:
            self.diff_kernel = nn.Parameter(init_kernel)
        else:
            self.register_buffer('diff_kernel', init_kernel)

        self.pad_size = kernel_size // 2

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """Approximate du/dt for inputs shaped [B, T, C]."""

        bsz, steps, n_dim = u.shape
        u_conv = u.permute(0, 2, 1).reshape(bsz * n_dim, 1, steps)
        u_padded = F.pad(u_conv, (self.pad_size, self.pad_size), mode='replicate')
        kernel = (self.diff_kernel / self.dt).to(device=u_padded.device, dtype=u_padded.dtype)
        v_conv = F.conv1d(u_padded, kernel)
        return v_conv.view(bsz, n_dim, steps).permute(0, 2, 1)

    def get_antisymmetry_loss(self) -> torch.Tensor:
        """Penalty that keeps the learned kernel close to an antisymmetric derivative."""

        kernel = self.diff_kernel.squeeze()
        kernel_flipped = torch.flip(kernel, dims=[0])
        return F.mse_loss(kernel, -kernel_flipped)

    def get_effective_coefficients(self):
        """Return the current 1D differentiation kernel on CPU."""

        return self.diff_kernel.squeeze().detach().cpu().numpy()

    def extra_repr(self) -> str:
        return f'kernel_size={self.kernel_size}, dt={self.dt}, learnable={self.learnable}'
