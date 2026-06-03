"""
可逆实例归一化 (Reversible Instance Normalization)

用于时序预测中的分布偏移问题。目前未接入主训练管线。
参考: https://github.com/ts-kim/RevIN
"""

import torch
import torch.nn as nn
from torch import Tensor


class RevIN(nn.Module):
    """
    RevIN: 输入端归一化，输出端反归一化

    Args:
        num_features: 特征/通道数量
        eps: 数值稳定性常数
        affine: 是否使用可学习仿射参数
        subtract_last: True则减去最后一个时间点的值，False则减去均值
    """

    def __init__(self, num_features: int, eps: float = 1e-5,
                 affine: bool = True, subtract_last: bool = False):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.subtract_last = subtract_last
        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(num_features))
            self.affine_bias = nn.Parameter(torch.zeros(num_features))
        self.mean = self.stdev = self.last = None

    def forward(self, x: Tensor, mode: str) -> Tensor:
        if mode == 'norm':
            self._get_statistics(x)
            return self._normalize(x)
        elif mode == 'denorm':
            return self._denormalize(x)
        raise NotImplementedError(f"Mode '{mode}' not supported.")

    def _get_statistics(self, x):
        dim2reduce = tuple(range(1, x.ndim - 1))
        if self.subtract_last:
            self.last = x[:, -1:, :].detach()
        else:
            self.mean = torch.mean(x, dim=dim2reduce, keepdim=True).detach()
        self.stdev = torch.sqrt(
            torch.var(x, dim=dim2reduce, keepdim=True, unbiased=False) + self.eps).detach()

    def _normalize(self, x):
        x = x - (self.last if self.subtract_last else self.mean)
        x = x / self.stdev
        if self.affine:
            x = x * self.affine_weight + self.affine_bias
        return x

    def _denormalize(self, x):
        if self.affine:
            x = (x - self.affine_bias) / (self.affine_weight + self.eps ** 2)
        x = x * self.stdev
        x = x + (self.last if self.subtract_last else self.mean)
        return x
