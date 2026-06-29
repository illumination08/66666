from datetime import datetime, timedelta, timezone
from typing import Dict, Optional


class HyperParameters:
    """Central training configuration used by train.py."""

    def __init__(self):
        # Data and split selection.
        self.data_path = 'data1/MRF50_normal.mat'
        self.n_dof = 3
        self.dt = 0.02
        self.use_input_normalization = True
        self.normalization_percentile = 95.0
        self.use_physics_state_features = True
        # Channels coming directly from the .mat physics_state_tf array.
        self.physics_state_raw_dim = 7
        # Signed cumulative ground-motion features appended in Python. Existing
        # physics channels are all |ag|/ag**2 (sign-blind); these add directional
        # history so the model can infer residual-drift sign in the tail.
        self.use_signed_features = True
        self.signed_feature_types = ('vel', 'disp')
        n_signed_channels = (
            len(self.signed_feature_types) if self.use_signed_features else 0
        )
        self.physics_state_dim = self.physics_state_raw_dim + n_signed_channels
        self.physics_state_proj_dim = 16
        self.cluster_assignment_path = 'data1/clustered_split_assignments.csv'
        self.anomaly_global_indices = (215, 284)
        self.hard_cluster_ids = (4, 5)
        self.hardest_k = 10
        self.select_main_weight = 0.5
        self.select_hard_cluster_weight = 0.3
        self.select_hardest_k_weight = 0.2

        # Ground-motion event encoder.
        self.event_local_dim = 12
        self.event_global_dim = 12
        self.event_raw_dim = 1
        self.event_patch_len = 12
        self.event_stride = 8
        self.event_transformer_model_dim = 128
        self.event_transformer_heads = 8
        self.event_transformer_layers = 1
        self.event_transformer_ff_dim = 128
        self.event_conv_hidden_dim = 32

        # Displacement response model.
        self.lstm_hidden_size = 128
        self.lstm_num_layers = 2
        self.response_ffn_hidden_dim = 128
        self.use_slow_state_branch = True
        self.slow_state_dim = 16
        # Gated residual-offset head: a per-floor permanent offset applied only in
        # the free-vibration tail via an energy-progress gate, decoupling the DC
        # offset from the oscillatory waveform.
        self.use_residual_head = True
        self.residual_head_hidden = 64
        self.residual_energy_index = 6  # f7 = normalized cumulative energy in physics_state
        self.residual_gate_threshold = 0.85
        self.use_physics_state_in_fast = False

        self.model_dropout = 0.1
        self.model_activation = 'gelu'

        # DataLoader settings.
        self.train_batch_size = 10
        self.val_batch_size = 48
        self.test_batch_size = 50

        # Loss terms and task balancing.
        self.loss_inter_u_weight = 1.0
        self.enable_freq_loss = True
        self.loss_freq_inter_u_weight = 5.0
        self.freq_loss_type = 'MAE'
        self.freq_spectrum_type = 'complex'
        self.loss_slow_state_norm_weight = 0.001
        self.hard_cluster_loss_weight = 1.2
        # Tail DC (residual-drift) loss: explicitly match the tail-averaged
        # displacement per floor, which MSE/freq losses are nearly blind to.
        self.loss_tail_dc_weight = 20.0
        self.tail_dc_fraction = 0.25

        # Optimizer and scheduler.
        self.learning_rate = 1e-3
        self.scheduler_factor = 0.5
        self.scheduler_patience = 30

        # Training loop and evaluation diagnostics.
        self.num_epochs = 600
        self.random_seed = 42
        self.log_interval_epochs = 1
        self.enable_model_diagnostics = True

    def to_dict(self) -> Dict:
        """Return a serializable snapshot of the active hyperparameters."""

        return {
            'data_path': self.data_path,
            'n_dof': self.n_dof,
            'dt': self.dt,
            'use_input_normalization': self.use_input_normalization,
            'normalization_percentile': self.normalization_percentile,
            'use_physics_state_features': self.use_physics_state_features,
            'physics_state_raw_dim': self.physics_state_raw_dim,
            'physics_state_dim': self.physics_state_dim,
            'physics_state_proj_dim': self.physics_state_proj_dim,
            'use_signed_features': self.use_signed_features,
            'signed_feature_types': self.signed_feature_types,
            'cluster_assignment_path': self.cluster_assignment_path,
            'anomaly_global_indices': self.anomaly_global_indices,
            'hard_cluster_ids': self.hard_cluster_ids,
            'hardest_k': self.hardest_k,
            'select_main_weight': self.select_main_weight,
            'select_hard_cluster_weight': self.select_hard_cluster_weight,
            'select_hardest_k_weight': self.select_hardest_k_weight,
            'event_local_dim': self.event_local_dim,
            'event_global_dim': self.event_global_dim,
            'event_raw_dim': self.event_raw_dim,
            'event_patch_len': self.event_patch_len,
            'event_stride': self.event_stride,
            'event_transformer_model_dim': self.event_transformer_model_dim,
            'event_transformer_heads': self.event_transformer_heads,
            'event_transformer_layers': self.event_transformer_layers,
            'event_transformer_ff_dim': self.event_transformer_ff_dim,
            'event_conv_hidden_dim': self.event_conv_hidden_dim,
            'lstm_hidden_size': self.lstm_hidden_size,
            'lstm_num_layers': self.lstm_num_layers,
            'response_ffn_hidden_dim': self.response_ffn_hidden_dim,
            'use_slow_state_branch': self.use_slow_state_branch,
            'slow_state_dim': self.slow_state_dim,
            'use_physics_state_in_fast': self.use_physics_state_in_fast,
            'use_residual_head': self.use_residual_head,
            'residual_head_hidden': self.residual_head_hidden,
            'residual_energy_index': self.residual_energy_index,
            'residual_gate_threshold': self.residual_gate_threshold,
            'model_dropout': self.model_dropout,
            'model_activation': self.model_activation,
            'train_batch_size': self.train_batch_size,
            'val_batch_size': self.val_batch_size,
            'test_batch_size': self.test_batch_size,
            'loss_inter_u_weight': self.loss_inter_u_weight,
            'enable_freq_loss': self.enable_freq_loss,
            'loss_freq_inter_u_weight': self.loss_freq_inter_u_weight,
            'freq_loss_type': self.freq_loss_type,
            'freq_spectrum_type': self.freq_spectrum_type,
            'loss_slow_state_norm_weight': self.loss_slow_state_norm_weight,
            'hard_cluster_loss_weight': self.hard_cluster_loss_weight,
            'loss_tail_dc_weight': self.loss_tail_dc_weight,
            'tail_dc_fraction': self.tail_dc_fraction,
            'learning_rate': self.learning_rate,
            'scheduler_factor': self.scheduler_factor,
            'scheduler_patience': self.scheduler_patience,
            'num_epochs': self.num_epochs,
            'random_seed': self.random_seed,
            'log_interval_epochs': self.log_interval_epochs,
            'enable_model_diagnostics': self.enable_model_diagnostics,
        }

    def save_to_txt(self, filepath: str, additional_info: Optional[Dict] = None):
        """Save hyperparameters and run-level metrics into one text report."""

        beijing_tz = timezone(timedelta(hours=8))
        now = datetime.now(beijing_tz).strftime('%Y-%m-%d %H:%M:%S')

        sections = [
            ('Data', [
                'data_path',
                'n_dof',
                'dt',
                'use_input_normalization',
                'normalization_percentile',
                'use_physics_state_features',
                'physics_state_raw_dim',
                'physics_state_dim',
                'physics_state_proj_dim',
                'use_signed_features',
                'signed_feature_types',
                'cluster_assignment_path',
                'anomaly_global_indices',
                'hard_cluster_ids',
                'hardest_k',
                'select_main_weight',
                'select_hard_cluster_weight',
                'select_hardest_k_weight',
            ]),
            ('Event Encoder', [
                'event_local_dim',
                'event_global_dim',
                'event_raw_dim',
                'event_patch_len',
                'event_stride',
                'event_transformer_model_dim',
                'event_transformer_heads',
                'event_transformer_layers',
                'event_transformer_ff_dim',
                'event_conv_hidden_dim',
            ]),
            ('Displacement Model', [
                'lstm_hidden_size',
                'lstm_num_layers',
                'response_ffn_hidden_dim',
                'use_slow_state_branch',
                'slow_state_dim',
                'use_physics_state_in_fast',
                'use_residual_head',
                'residual_head_hidden',
                'residual_energy_index',
                'residual_gate_threshold',
                'model_dropout',
                'model_activation',
            ]),
            ('Loader', [
                'train_batch_size',
                'val_batch_size',
                'test_batch_size',
            ]),
            ('Loss', [
                'loss_inter_u_weight',
                'enable_freq_loss',
                'loss_freq_inter_u_weight',
                'freq_loss_type',
                'freq_spectrum_type',
                'loss_slow_state_norm_weight',
                'hard_cluster_loss_weight',
                'loss_tail_dc_weight',
                'tail_dc_fraction',
            ]),
            ('Optimizer', ['learning_rate', 'scheduler_factor', 'scheduler_patience']),
            ('Training', [
                'num_epochs',
                'random_seed',
                'log_interval_epochs',
                'enable_model_diagnostics',
            ]),
        ]

        params = self.to_dict()
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write('=' * 70 + '\n')
            f.write('MS-PhyLSTM Hyper-Parameters\n')
            f.write('=' * 70 + '\n\n')
            f.write(f'Generated at (UTC+8): {now}\n\n')

            for section, keys in sections:
                f.write('-' * 70 + '\n')
                f.write(f'{section}\n')
                f.write('-' * 70 + '\n')
                for key in keys:
                    f.write(f'  {key:36s} {params.get(key, "N/A")}\n')
                f.write('\n')

            if additional_info:
                f.write('=' * 70 + '\n')
                f.write('Additional Info\n')
                f.write('=' * 70 + '\n')
                for key, value in additional_info.items():
                    f.write(f'  {key}: {value}\n')
