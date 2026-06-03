from typing import Dict, Optional

import torch
from torch.utils.data import DataLoader

from losses.famo import FAMOBalancer
from losses.physics_loss import EnhancedPhysicsLoss
from models.phylstm3 import PhyLSTM3


def sync_cuda_if_needed(device: str) -> None:
    """Synchronize CUDA before wall-clock timing when running on GPU."""

    if isinstance(device, str) and device.startswith('cuda') and torch.cuda.is_available():
        torch.cuda.synchronize()


class PhyLSTM3Trainer:
    """Own the train/validate loops and gradient diagnostics for one model."""

    def __init__(
        self,
        model: PhyLSTM3,
        loss_fn: EnhancedPhysicsLoss,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        famo: Optional[FAMOBalancer] = None,
    ):
        self.model = model.to(device)
        self.loss_fn = loss_fn.to(device)
        self.famo = famo
        self.device = device
        self.non_blocking = device.startswith('cuda')
        self.grad_module_map = self._build_grad_module_map()

    def _build_grad_module_map(self) -> Dict[str, list[torch.nn.Module]]:
        """Map log keys to submodules whose gradient norms should be tracked."""

        branch_b = getattr(self.model, 'branch_b', None)
        module_map: Dict[str, list[torch.nn.Module]] = {}
        if branch_b is None:
            return module_map

        for key, modules in [
            ('grad_event_encoder', [getattr(branch_b, 'event_encoder', None)]),
            ('grad_trunk_lstm', [getattr(branch_b, 'trunk_lstm', None)]),
            ('grad_response_branch', [getattr(branch_b, 'response_branch', None)]),
            ('grad_integration_pathway', [getattr(branch_b, 'integration_pathway', None)]),
            ('grad_cross_branch_refinement', [getattr(branch_b, 'cross_branch_refinements', None)]),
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
            'loss_inter_u_base': 0.0,
            'loss_inter_v': 0.0,
            'loss_u_to_v_consistency': 0.0,
            'loss_freq_inter_u': 0.0,
            'loss_freq_inter_v': 0.0,
            'loss_group_u': 0.0,
            'loss_group_v': 0.0,
            'loss_group_consistency': 0.0,
            'famo_w_u': 0.0,
            'famo_w_v': 0.0,
            'famo_w_consistency': 0.0,
            'total_loss': 0.0,
        }
        for key in self.grad_module_map:
            epoch_losses[key] = 0.0
        n_batches = 0
        epoch_group_losses = []

        for batch in train_loader:
            ag = batch['ag'].to(self.device, non_blocking=self.non_blocking)
            physics_state = batch.get('physics_state')
            if physics_state is not None:
                physics_state = physics_state.to(self.device, non_blocking=self.non_blocking)
            targets = {
                'inter_u': batch['inter_u'].to(self.device, non_blocking=self.non_blocking),
                'inter_v': batch['inter_v'].to(self.device, non_blocking=self.non_blocking),
            }
            sample_weight = batch.get('sample_weight')
            if sample_weight is not None:
                sample_weight = sample_weight.to(self.device, non_blocking=self.non_blocking)

            optimizer.zero_grad(set_to_none=True)
            outputs = self.model(ag, physics_state=physics_state)
            if self.famo is None:
                loss, loss_dict = self.loss_fn(
                    outputs,
                    targets,
                    ag,
                    epoch=epoch,
                    sample_weight=sample_weight,
                )
            else:
                loss, loss_dict, group_losses = self.loss_fn.forward_with_famo(
                    outputs,
                    targets,
                    ag,
                    self.famo.get_weights(),
                    epoch=epoch,
                    sample_weight=sample_weight,
                )
                epoch_group_losses.append(group_losses)

            loss.backward()
            grad_stats = self._collect_grad_norms()
            optimizer.step()

            for key in epoch_losses:
                epoch_losses[key] += loss_dict.get(key, 0.0)
            for key, value in grad_stats.items():
                epoch_losses[key] += value
            n_batches += 1

        if self.famo is not None and epoch_group_losses:
            group_tensor = torch.tensor(epoch_group_losses, dtype=torch.float32)
            avg_group_losses = group_tensor.mean(dim=0).tolist()
            self.famo.step(avg_group_losses)

        for key in epoch_losses:
            epoch_losses[key] /= n_batches
        return epoch_losses

    def validate(self, val_loader: DataLoader, epoch: int = 0) -> Dict[str, float]:
        """Run one validation epoch with the same loss bookkeeping as training."""

        self.model.eval()
        epoch_losses = {
            'loss_inter_u': 0.0,
            'loss_inter_u_base': 0.0,
            'loss_inter_v': 0.0,
            'loss_u_to_v_consistency': 0.0,
            'loss_freq_inter_u': 0.0,
            'loss_freq_inter_v': 0.0,
            'loss_group_u': 0.0,
            'loss_group_v': 0.0,
            'loss_group_consistency': 0.0,
            'famo_w_u': 0.0,
            'famo_w_v': 0.0,
            'famo_w_consistency': 0.0,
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
                    'inter_v': batch['inter_v'].to(self.device, non_blocking=self.non_blocking),
                }
                sample_weight = batch.get('sample_weight')
                if sample_weight is not None:
                    sample_weight = sample_weight.to(self.device, non_blocking=self.non_blocking)

                outputs = self.model(ag, physics_state=physics_state)
                if self.famo is None:
                    _, loss_dict = self.loss_fn(
                        outputs,
                        targets,
                        ag,
                        epoch=epoch,
                        sample_weight=sample_weight,
                    )
                else:
                    _, loss_dict, _ = self.loss_fn.forward_with_famo(
                        outputs,
                        targets,
                        ag,
                        self.famo.get_weights(),
                        epoch=epoch,
                        sample_weight=sample_weight,
                    )

                for key in epoch_losses:
                    epoch_losses[key] += loss_dict.get(key, 0.0)
                n_batches += 1

        for key in epoch_losses:
            epoch_losses[key] /= n_batches
        return epoch_losses
