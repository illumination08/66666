from typing import Dict, Optional

import torch
from torch.utils.data import DataLoader

from losses.displacement_loss import DisplacementLoss
from models.ms_phylstm import MSPhyLSTM


def resolve_device() -> str:
    """Choose the fastest available training device."""

    if torch.cuda.is_available():
        return 'cuda'
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def sync_device_if_needed(device: str) -> None:
    """Synchronize accelerator work before wall-clock timing."""

    if isinstance(device, str) and device.startswith('cuda') and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif device == 'mps' and hasattr(torch, 'mps') and torch.backends.mps.is_available():
        torch.mps.synchronize()


def sync_cuda_if_needed(device: str) -> None:
    """Backward-compatible wrapper for older imports."""

    sync_device_if_needed(device)


class MSPhyLSTMTrainer:
    """Own the train/validate loops and gradient diagnostics for one model."""

    def __init__(
        self,
        model: MSPhyLSTM,
        loss_fn: DisplacementLoss,
        device: Optional[str] = None,
    ):
        if device is None:
            device = resolve_device()
        self.model = model.to(device)
        self.loss_fn = loss_fn.to(device)
        self.device = device
        self.non_blocking = device.startswith('cuda')
        self.grad_module_map = self._build_grad_module_map()

    def _build_grad_module_map(self) -> Dict[str, list[torch.nn.Module]]:
        """Map log keys to submodules whose gradient norms should be tracked."""

        module_map: Dict[str, list[torch.nn.Module]] = {}

        for key, modules in [
            ('grad_event_encoder', [getattr(self.model, 'event_encoder', None)]),
            ('grad_response_lstm', [getattr(self.model, 'response_lstm', None)]),
            ('grad_slow_state_branch', [getattr(self.model, 'slow_state_branch', None)]),
            ('grad_response_head', [getattr(self.model, 'response_head', None)]),
        ]:
            valid_modules = [module for module in modules if module is not None]
            if valid_modules:
                module_map[key] = valid_modules
        return module_map

    def _collect_grad_norms(self) -> Dict[str, float]:
        """Compute per-module gradient L2 norms after backward()."""

        grad_stats: Dict[str, float] = {}
        for key, modules in self.grad_module_map.items():
            sq_norm = 0.0
            has_grad = False
            for module in modules:
                for param in module.parameters():
                    if param.grad is None:
                        continue
                    grad = param.grad.detach()
                    sq_norm += float(torch.sum(grad * grad).item())
                    has_grad = True
            grad_stats[key] = sq_norm ** 0.5 if has_grad else 0.0
        return grad_stats

    def train_epoch(
        self,
        train_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        epoch: int = 0,
    ) -> Dict[str, float]:
        """Run one training epoch and return averaged scalar logs."""

        self.model.train()
        epoch_losses = {
            'loss_inter_u': 0.0,
            'loss_freq_inter_u': 0.0,
            'loss_tail_inter_u': 0.0,
            'loss_slow_state_norm': 0.0,
            'floor_loss_mean': 0.0,
            'total_loss': 0.0,
        }
        for key in self.grad_module_map:
            epoch_losses[key] = 0.0
        n_batches = 0

        for batch in train_loader:
            ag = batch['ag'].to(self.device, non_blocking=self.non_blocking)
            physics_state = batch.get('physics_state')
            if physics_state is not None:
                physics_state = physics_state.to(self.device, non_blocking=self.non_blocking)
            targets = {
                'inter_u': batch['inter_u'].to(self.device, non_blocking=self.non_blocking),
            }
            sample_weight = batch.get('sample_weight')
            if sample_weight is not None:
                sample_weight = sample_weight.to(self.device, non_blocking=self.non_blocking)
            tail_mask = batch.get('tail_mask')
            if tail_mask is not None:
                tail_mask = tail_mask.to(self.device, non_blocking=self.non_blocking)

            optimizer.zero_grad(set_to_none=True)
            outputs = self.model(ag, physics_state=physics_state)
            loss, loss_dict = self.loss_fn(
                outputs,
                targets,
                sample_weight=sample_weight,
                time_weight=tail_mask,
            )

            loss.backward()
            grad_stats = self._collect_grad_norms()
            optimizer.step()

            for key in epoch_losses:
                epoch_losses[key] += loss_dict.get(key, 0.0)
            for key, value in grad_stats.items():
                epoch_losses[key] += value
            n_batches += 1

        for key in epoch_losses:
            epoch_losses[key] /= n_batches
        return epoch_losses

    def validate(self, val_loader: DataLoader, epoch: int = 0) -> Dict[str, float]:
        """Run one validation epoch with the same loss bookkeeping as training."""

        self.model.eval()
        epoch_losses = {
            'loss_inter_u': 0.0,
            'loss_freq_inter_u': 0.0,
            'loss_tail_inter_u': 0.0,
            'loss_slow_state_norm': 0.0,
            'floor_loss_mean': 0.0,
            'total_loss': 0.0,
        }
        n_batches = 0

        with torch.inference_mode():
            for batch in val_loader:
                ag = batch['ag'].to(self.device, non_blocking=self.non_blocking)
                physics_state = batch.get('physics_state')
                if physics_state is not None:
                    physics_state = physics_state.to(self.device, non_blocking=self.non_blocking)
                targets = {
                    'inter_u': batch['inter_u'].to(self.device, non_blocking=self.non_blocking),
                }
                sample_weight = batch.get('sample_weight')
                if sample_weight is not None:
                    sample_weight = sample_weight.to(self.device, non_blocking=self.non_blocking)
                tail_mask = batch.get('tail_mask')
                if tail_mask is not None:
                    tail_mask = tail_mask.to(self.device, non_blocking=self.non_blocking)

                outputs = self.model(ag, physics_state=physics_state)
                _, loss_dict = self.loss_fn(
                    outputs,
                    targets,
                    sample_weight=sample_weight,
                    time_weight=tail_mask,
                )

                for key in epoch_losses:
                    epoch_losses[key] += loss_dict.get(key, 0.0)
                n_batches += 1

        for key in epoch_losses:
            epoch_losses[key] /= n_batches
        return epoch_losses
