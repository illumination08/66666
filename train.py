import os
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from config import HyperParameters
from losses.famo import FAMOBalancer
from losses.physics_loss import EnhancedPhysicsLoss
from models.phylstm3 import PhyLSTM3
from training.data import (
    MRFDataset,
    apply_input_normalization,
    build_input_normalizer,
    load_cluster_assignments,
    load_mrf_data,
)
from training.engine import PhyLSTM3Trainer, sync_cuda_if_needed
from training.evaluation import (
    build_p0_metric_groups,
    build_cluster_metric_groups,
    build_sample_diagnostics,
    compute_hard_aware_selection_score,
    compute_tail_diagnostics,
    evaluate_predictions,
    print_and_save_evaluation_report,
    save_sample_diagnostics_csv,
    save_model_diagnostics_csv,
    save_model_diagnostics_summary,
    slice_metric_dict_by_indices,
    summarize_model_diagnostics,
    summarize_p0_metric_groups,
    summarize_metric_group,
)
from training.visualization import (
    plot_correlation_histogram,
    plot_gradient_history,
    plot_metrics_overview,
    plot_training_history,
    save_ranked_prediction_plots,
)
from utils.experiment import create_experiment_folder
from utils.metrics import evaluate_batch_metrics


def _resolve_validation_loss(best_val_loss: float) -> str:
    #判断是否为实数，是则返回；如果不是，则返回N/A
    if np.isfinite(best_val_loss):
        return f'{best_val_loss:.4e}'
    return 'N/A'


def _resolve_validation_score(score: float) -> str:

    if np.isfinite(score):
        return f'{score:.6f}'
    return 'N/A'


def _get_current_lr(optimizer: torch.optim.Optimizer) -> float:
    '''参数组param_groups大概形式为
    [
    {
        'params': [...模型所有可训练参数...],
        'lr': 0.001,
        'betas': (0.9, 0.999),
        'eps': 1e-08,
        'weight_decay': 0,
        'amsgrad': False,
        ...
    }
    ]    
    '''
    return float(optimizer.param_groups[0]['lr'])


def _build_epoch_log(
    *,
    epoch: int,
    total_epochs: int,
    train_loss: float,
    val_loss: float,
    best_val_loss: float,
    val_select_score: float,
    best_val_select_score: float,
    avg_epoch_time: float,
    lr: float,
) -> str:
    """每轮日志打印内容."""

    parts = [
        f'Epoch {epoch}/{total_epochs}',
        'Mode=dual_u_v_shared_stem',
        f'TrainLoss={train_loss:.4e}',    #：.4 保留四位小数；e科学技术法
        f'ValLoss={val_loss:.4e}',
        f'Best={_resolve_validation_loss(best_val_loss)}',
        f'ValScore={_resolve_validation_score(val_select_score)}',
        f'BestScore={_resolve_validation_score(best_val_select_score)}',
        f'AvgEpochTime={avg_epoch_time:.2f}s',
        f'LR={lr:.2e}',
    ]
    return ' | '.join(parts)        #' | '.join(parts) 指在每个字符间用|拼接。


def _summarize_branch_b_parameter_stats(model: PhyLSTM3) -> dict[str, dict[str, float]]:
    """统计各部分参数的状态"""

    branch_b = getattr(model, 'branch_b', None)   #getattr(model,'branch_b',None),getattr获得属性；model对象；'branch_b'属性名;None默认值
    if branch_b is None:
        return {}

    module_specs = [
        ('event_encoder', getattr(branch_b, 'event_encoder', None)),
        ('trunk_lstm', getattr(branch_b, 'trunk_lstm', None)),
        ('response_branch', getattr(branch_b, 'response_branch', None)),
        ('integration_pathway', getattr(branch_b, 'integration_pathway', None)),
    ]

    summary: dict[str, dict[str, float]] = {}
    for name, module in module_specs:
        if module is None:
            continue
        params = [param.detach().reshape(-1) for param in module.parameters()]   
        '''
        module.parameters(),该部分可学习的参数；.detach()从计算图中剥离；pytorch中reshape(-1)，mean reshape(-1,,),拉平为一维向量，顺序从最后（最右/最内部）一个维度开始;
        例如[[1,2,3],[4,5,6]]----[1,2,3,4,5,6]
        '''
        if not params:
            continue
        flat = torch.cat(params)
        summary[name] = {
            'num_params': float(flat.numel()),
            'l2_norm': float(torch.linalg.vector_norm(flat).item()),
            'mean_abs': float(flat.abs().mean().item()),
            'max_abs': float(flat.abs().max().item()),
        }
    return summary


def _save_parameter_diagnostics(summary: dict[str, dict[str, float]], save_path: str) -> None:
    """Persist parameter statistics as a plain-text report."""

    if not summary:
        return

    lines = ['BranchB Parameter Diagnostics', '=' * 60]
    for module_name, stats in summary.items():
        lines.append(module_name)
        lines.append(f"  num_params: {int(stats['num_params'])}")
        lines.append(f"  l2_norm: {stats['l2_norm']:.6f}")
        lines.append(f"  mean_abs: {stats['mean_abs']:.6f}")
        lines.append(f"  max_abs: {stats['max_abs']:.6f}")
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


def _get_context_residual_alphas(model: PhyLSTM3) -> dict[str, float]:
    """Read learned context-residual scaling factors for logging."""

    branch_b = getattr(model, 'branch_b', None)
    response_branch = getattr(branch_b, 'response_branch', None) if branch_b is not None else None
    if response_branch is None or not hasattr(response_branch, 'get_context_residual_alphas'):  #hasattr 判断对象是否含有某个属性；
        return {'alpha_v': 0.0, 'alpha_u': 0.0}
    return response_branch.get_context_residual_alphas()


def _build_dataloader_kwargs(hp: HyperParameters) -> dict:
    """Build DataLoader kwargs with optional persistent workers."""
    '''
    先一次性读取 .mat 数据文件
    → 构造 MRFDataset，把数据放在 CPU 内存里
    → DataLoader worker 根据索引取样本
    → worker 把多个样本拼成 batch
    → 主进程拿到 batch
    → 在 [training/engine.py:102](d:/yjxdesign2/future/training/engine.py:102) 搬到 GPU
    → 模型计算
    '''
    num_workers = max(0, int(hp.loader_num_workers))
    kwargs = {
        'pin_memory': torch.cuda.is_available(),
        'num_workers': num_workers,
    }
    if num_workers > 0:
        kwargs['persistent_workers'] = bool(hp.loader_persistent_workers)
    return kwargs


def _build_train_sample_weights(
    *,
    global_indices: np.ndarray,  #（训练集）样本的全局编号，0based
    cluster_ids_all: np.ndarray, #全体样本的cluster编号；
    hp: HyperParameters,
) -> np.ndarray:
    """Assign larger sample weights to hard clusters during loss computation."""

    weights = np.ones(len(global_indices), dtype=np.float32)
    #查看训练集中的样本cluster编号是否在hard_cluster_ids里，在，则在该位置输出True,否则输出false;
    hard_mask = np.isin(cluster_ids_all[global_indices], np.asarray(hp.hard_cluster_ids, dtype=np.int64))
    anomaly_mask = np.isin(global_indices, np.asarray(hp.anomaly_global_indices, dtype=np.int64))
    weights[hard_mask & ~anomaly_mask] = float(hp.hard_cluster_loss_weight)
    return weights


def _evaluate_selection_score(
    *,
    model: PhyLSTM3,
    data_loader: DataLoader,
    device: str,
    dt: float,
    global_indices: np.ndarray,
    cluster_ids: np.ndarray,
    hp: HyperParameters,
) -> dict[str, float]:
    """Evaluate the hard-aware validation selection score on one loader."""

    results = evaluate_predictions(
        model,
        data_loader,
        device,
        target_scale=None,
        velocity_scale=None,
        diagnostics_enabled=False,
    )
    metrics = evaluate_batch_metrics(results, dt=dt)
    return compute_hard_aware_selection_score(
        metrics,
        global_indices,
        cluster_ids,
        anomaly_global_indices=hp.anomaly_global_indices,
        hard_cluster_ids=hp.hard_cluster_ids,
        hard_k=hp.hardest_k,
        main_weight=hp.select_main_weight,
        hard_cluster_weight=hp.select_hard_cluster_weight,
        hardest_k_weight=hp.select_hardest_k_weight,
    )


def main():
    """Run one full training, selection, evaluation, and export pipeline."""

    hp = HyperParameters()
    experiment_dir = create_experiment_folder()

    torch.set_default_dtype(torch.float32)
    torch.manual_seed(hp.random_seed)
    np.random.seed(hp.random_seed)

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Using device: {device}')
    print(f'Default torch dtype: {torch.get_default_dtype()}')
    print(f'TF32 enabled: {torch.cuda.is_available() and torch.backends.cuda.matmul.allow_tf32}')
    print(f'DataLoader workers: {hp.loader_num_workers}')

    data = load_mrf_data(hp.data_path)
    print(
        f"Loaded: X={data['X'].shape}, Y={data['Y'].shape}, V={data['V'].shape} | "
        f"train={len(data['train_idx'])}, val={len(data['val_idx'])}, test={len(data['test_idx'])}"
    )

    X_raw = data['X']       #为归一化的输入ag
    Y = data['Y']
    V = data['V']
    physics_state = data.get('physics_state')
    train_idx = data['train_idx']
    val_idx = data['val_idx']
    test_idx = data['test_idx']
    X = X_raw

    if hp.use_physics_state_features:
        if physics_state is None:
            raise ValueError('use_physics_state_features=True, but physics_state_tf is missing from data_path.')
        if physics_state.shape[:2] != X_raw.shape:    #判断前两位的维度是否相同
            raise ValueError(
                f'physics_state_tf shape {physics_state.shape} does not match input_tf shape {X_raw.shape}.'
            )
        if physics_state.shape[-1] != hp.physics_state_dim:
            raise ValueError(
                f'physics_state_tf last dim {physics_state.shape[-1]} != physics_state_dim {hp.physics_state_dim}.'
            )
        print(f'Physics state features enabled: {physics_state.shape}')
    else:
        physics_state = None

    cluster_ids_all = load_cluster_assignments(hp.cluster_assignment_path, n_samples=X_raw.shape[0])
    val_cluster_ids = cluster_ids_all[val_idx]
    test_cluster_ids = cluster_ids_all[test_idx]
    print(f'Cluster assignments loaded: {hp.cluster_assignment_path}')

    if hp.use_input_normalization:
        normalizer = build_input_normalizer(
            X_train=X_raw[train_idx],
            percentile=hp.normalization_percentile,
        )
        X = apply_input_normalization(X_raw, normalizer)
        print('\nInput normalization enabled:')
        print(f"  input |ag| p{hp.normalization_percentile:.0f}: {normalizer['input_scale']:.6f}")
        print('  target inter_u/inter_v: no normalization')
    else:
        normalizer = {
            'input_scale': np.float64(1.0),
            'target_scale': np.ones(hp.n_dof, dtype=np.float64),
            'velocity_scale': np.ones(hp.n_dof, dtype=np.float64),
            'percentile': 100.0,
        }

    train_sample_weights = _build_train_sample_weights(
        global_indices=train_idx,
        cluster_ids_all=cluster_ids_all,
        hp=hp,
    )
    print(
        f'Hard-cluster train weighting: clusters={hp.hard_cluster_ids}, '
        f'weight={hp.hard_cluster_loss_weight:.2f}, '
        f'weighted_samples={int(np.sum(train_sample_weights > 1.0))}'
    )
    #把训练数据封装成 PyTorch 标准数据集对象
    train_dataset = MRFDataset(
        X[train_idx],
        Y[train_idx],
        V[train_idx],
        sample_weight=train_sample_weights,
        physics_state=physics_state[train_idx] if physics_state is not None else None,
    )
    val_dataset = MRFDataset(
        X[val_idx],
        Y[val_idx],
        V[val_idx],
        physics_state=physics_state[val_idx] if physics_state is not None else None,
    )
    test_dataset = MRFDataset(
        X[test_idx],
        Y[test_idx],
        V[test_idx],
        physics_state=physics_state[test_idx] if physics_state is not None else None,
    )

    loader_kwargs = _build_dataloader_kwargs(hp)
    train_loader = DataLoader(
        train_dataset,
        batch_size=hp.train_batch_size,
        shuffle=True,
        **loader_kwargs,            #**的作用是把字典 loader_kwargs 中的每一个键值对，都转换为一个独立的关键字参数传递给函数。
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=hp.val_batch_size,
        shuffle=False,
        **loader_kwargs,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=hp.test_batch_size,
        shuffle=False,
        **loader_kwargs,
    )

    model = PhyLSTM3(
        dt=hp.dt,
        n_dof=hp.n_dof,

        event_local_dim=hp.event_local_dim,
        event_global_dim=hp.event_global_dim,
        event_raw_dim=hp.event_raw_dim,
        event_patch_len=hp.event_patch_len,
        event_stride=hp.event_stride,
        event_transformer_model_dim=hp.event_transformer_model_dim,
        event_transformer_heads=hp.event_transformer_heads,
        event_transformer_layers=hp.event_transformer_layers,
        event_transformer_ff_dim=hp.event_transformer_ff_dim,
        event_conv_hidden_dim=hp.event_conv_hidden_dim,
        physics_state_dim=hp.physics_state_dim if hp.use_physics_state_features else 0,
        physics_state_proj_dim=hp.physics_state_proj_dim if hp.use_physics_state_features else 0,
        
        lstm_hidden_size=hp.lstm_hidden_size,
        lstm_num_layers=hp.lstm_num_layers,
        
        velocity_project_dim=hp.velocity_project_dim,
        displacement_project_dim=hp.displacement_project_dim,
        context_residual_init_scale=hp.context_residual_init_scale,
        velocity_conv_kernel_size=hp.velocity_conv_kernel_size,
        velocity_hidden_dim=hp.velocity_hidden_dim,
        velocity_num_layers=hp.velocity_num_layers,
        velocity_decoder_hidden_dim=hp.velocity_decoder_hidden_dim,
        displacement_conv_kernel_size=hp.displacement_conv_kernel_size,
        displacement_hidden_dim=hp.displacement_hidden_dim,
        displacement_num_layers=hp.displacement_num_layers,
        displacement_decoder_hidden_dim=hp.displacement_decoder_hidden_dim,
        use_integration_pathway=hp.use_integration_pathway,
        
        integration_method=hp.integration_method,
        integration_hidden_dim=hp.integration_hidden_dim,
        integration_num_layers=hp.integration_num_layers,
        integration_init_alpha=hp.integration_init_alpha,
        
        model_dropout=hp.model_dropout,
        model_activation=hp.model_activation,
    ).to(device)

    total_params = sum(param.numel() for param in model.parameters())
    trainable_params = sum(param.numel() for param in model.parameters() if param.requires_grad)
    print(f'Model parameters: {total_params:,} (trainable: {trainable_params:,})')

    loss_fn = EnhancedPhysicsLoss(
        lambda_inter_u=hp.loss_inter_u_weight,
        lambda_inter_v=hp.loss_inter_v_weight,
        lambda_inter_u_base=hp.loss_inter_u_base_weight,
        lambda_u_to_v_consistency=hp.loss_u_to_v_consistency_weight,
        use_freq_loss=hp.enable_freq_loss,
        lambda_freq_inter_u=hp.loss_freq_inter_u_weight,
        lambda_freq_inter_v=hp.loss_freq_inter_v_weight,
        freq_loss_type=hp.freq_loss_type,
        freq_spectrum_type=hp.freq_spectrum_type,
        dt=hp.dt,
        diff_kernel_size=hp.diff_kernel_size,
        diff_learnable=hp.diff_learnable,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=hp.learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=hp.scheduler_factor,
        patience=hp.scheduler_patience,
    )
    total_epochs = hp.num_epochs

    famo = None
    if hp.use_famo:
        famo = FAMOBalancer(
            n_tasks=3,
            temperature=hp.famo_temperature,
            momentum=hp.famo_momentum,
            warmup_epochs=hp.famo_warmup_epochs,
            min_weight=hp.famo_min_weight,
        )
        print(
            f'FAMO enabled: groups=[u_total, v_total, u_to_v], '
            f'temperature={hp.famo_temperature}, momentum={hp.famo_momentum}'
        )

    trainer = PhyLSTM3Trainer(
        model=model,
        loss_fn=loss_fn,
        device=device,
        famo=famo,
    )
    '''
    PhyLSTM3          = 模型结构，负责预测
    EnhancedPhysicsLoss = 损失函数，负责判断预测错多少
    Optimizer        = 参数更新器
    DataLoader       = 提供 batch
    PhyLSTM3Trainer  = 把上面这些东西组织成训练流程

    设置 model.train()
    → 从 train_loader 取 batch
    → batch 搬到 GPU
    → model 前向计算
    → loss_fn 算损失
    → loss.backward()
    → optimizer.step()
    → 记录每种 loss

    设置 model.eval()
    → 不计算梯度
    → 从 val_loader 取 batch
    → 搬到 GPU
    → model 前向计算
    → 计算验证 loss
    → 返回平均 loss
    '''
    history = {
        'train_loss': [],
        'val_loss': [],
        'loss_inter_u': [],
        'loss_inter_u_base': [],
        'loss_inter_v': [],
        'loss_u_to_v_consistency': [],
        'loss_freq_inter_u': [],
        'loss_freq_inter_v': [],
        'loss_group_u': [],
        'loss_group_v': [],
        'loss_group_consistency': [],
        'famo_w_u': [],
        'famo_w_v': [],
        'famo_w_consistency': [],
        'epoch_time': [],
        'val_select_score': [],
        'val_main_score': [],
        'val_hard_cluster_score': [],
        'val_hardest_k_score': [],
    }
    for key in trainer.grad_module_map:
        history[key] = []

    best_val_loss = float('inf')    #设置为正无穷；
    best_val_select_score = float('-inf')
    best_val_selection_score_parts = {}
    best_model_path = os.path.join(experiment_dir, 'best_model.pth')
    epoch_durations = []

    print(f'\nStarting training ({total_epochs} total epochs)...')
    for epoch in range(total_epochs):
        sync_cuda_if_needed(device)   #torch.cuda.synchronize();是一个同步屏障，它会阻塞主机线程，直到当前 CUDA 设备上所有 CUDA 流（stream）中的全部操作都完成。
        epoch_start = time.perf_counter()

        train_losses = trainer.train_epoch(train_loader, optimizer, epoch=epoch)
        val_losses = trainer.validate(val_loader, epoch=epoch)
        val_selection_score = _evaluate_selection_score(
            model=model,
            data_loader=val_loader,
            device=device,
            dt=data['dt'],
            global_indices=val_idx,
            cluster_ids=val_cluster_ids,
            hp=hp,
        )
        scheduler.step(val_losses['total_loss'])

        history['train_loss'].append(train_losses['total_loss'])
        history['val_loss'].append(val_losses['total_loss'])
        history['loss_inter_u'].append(train_losses['loss_inter_u'])
        history['loss_inter_u_base'].append(train_losses.get('loss_inter_u_base', 0.0))
        history['loss_inter_v'].append(train_losses['loss_inter_v'])
        history['loss_u_to_v_consistency'].append(train_losses['loss_u_to_v_consistency'])
        history['loss_freq_inter_u'].append(train_losses.get('loss_freq_inter_u', 0.0))
        history['loss_freq_inter_v'].append(train_losses.get('loss_freq_inter_v', 0.0))
        history['loss_group_u'].append(train_losses.get('loss_group_u', 0.0))
        history['loss_group_v'].append(train_losses.get('loss_group_v', 0.0))
        history['loss_group_consistency'].append(train_losses.get('loss_group_consistency', 0.0))
        history['famo_w_u'].append(train_losses.get('famo_w_u', 0.0))
        history['famo_w_v'].append(train_losses.get('famo_w_v', 0.0))
        history['famo_w_consistency'].append(train_losses.get('famo_w_consistency', 0.0))
        history['val_select_score'].append(val_selection_score['score'])
        history['val_main_score'].append(val_selection_score['main_overall_score'])
        history['val_hard_cluster_score'].append(val_selection_score['hard_cluster_score'])
        history['val_hardest_k_score'].append(val_selection_score['hardest_k_score'])
        #记录模型每个模块的梯度
        for key in trainer.grad_module_map:
            history[key].append(train_losses.get(key, 0.0))

        if val_losses['total_loss'] < best_val_loss:
            best_val_loss = val_losses['total_loss']
        if val_selection_score['score'] > best_val_select_score:
            best_val_select_score = val_selection_score['score']
            best_val_selection_score_parts = val_selection_score.copy()
            torch.save(model.state_dict(), best_model_path)

        sync_cuda_if_needed(device)
        epoch_duration = time.perf_counter() - epoch_start
        epoch_durations.append(epoch_duration)
        history['epoch_time'].append(epoch_duration)

        should_log = ((epoch + 1) % hp.log_interval_epochs == 0) or (epoch + 1 == total_epochs)
        if should_log:
            avg_epoch_time = float(np.mean(epoch_durations))
            current_lr = _get_current_lr(optimizer)
            print(_build_epoch_log(
                epoch=epoch + 1,
                total_epochs=total_epochs,
                train_loss=train_losses['total_loss'],
                val_loss=val_losses['total_loss'],
                best_val_loss=best_val_loss,
                val_select_score=val_selection_score['score'],
                best_val_select_score=best_val_select_score,
                avg_epoch_time=avg_epoch_time,
                lr=current_lr,
            ))

    print('\nTraining completed!')
    selected_checkpoint_path = None
    selected_checkpoint_tag = 'latest'
    if os.path.exists(best_model_path) and np.isfinite(best_val_select_score):
        selected_checkpoint_path = best_model_path
        selected_checkpoint_tag = 'best_hard_aware_model'

    if selected_checkpoint_path is not None:
        model.load_state_dict(torch.load(selected_checkpoint_path, map_location=device))
    else:
        torch.save(model.state_dict(), best_model_path)
        selected_checkpoint_path = best_model_path
        selected_checkpoint_tag = 'latest_saved_model'

    print(f'Using checkpoint for evaluation: {selected_checkpoint_tag}')

    print('\nEvaluating on test set...')
    results = evaluate_predictions(
        model,
        test_loader,
        device,
        target_scale=None,
        velocity_scale=None,
        diagnostics_enabled=hp.enable_model_diagnostics,
    )
    results['test_local_indices'] = np.arange(len(test_idx), dtype=np.int64)
    results['test_global_indices'] = test_idx.copy()

    all_metrics = evaluate_batch_metrics(results, dt=data['dt'])
    p0_metric_groups = build_p0_metric_groups(
        all_metrics,
        test_idx,
        hp.anomaly_global_indices,
    )
    p0_metric_summaries = summarize_p0_metric_groups(p0_metric_groups)
    cluster_metric_groups = build_cluster_metric_groups(
        all_metrics,
        test_idx,
        test_cluster_ids,
        hp.hard_cluster_ids,
        exclude_global_indices=hp.anomaly_global_indices,
    )
    cluster_metric_summaries = summarize_p0_metric_groups(cluster_metric_groups)
    test_selection_score = compute_hard_aware_selection_score(
        all_metrics,
        test_idx,
        test_cluster_ids,
        anomaly_global_indices=hp.anomaly_global_indices,
        hard_cluster_ids=hp.hard_cluster_ids,
        hard_k=hp.hardest_k,
        main_weight=hp.select_main_weight,
        hard_cluster_weight=hp.select_hard_cluster_weight,
        hardest_k_weight=hp.select_hardest_k_weight,
    )
    results['full_metrics'] = p0_metric_groups['full']
    results['main_metrics'] = p0_metric_groups['main']
    results['anomaly_metrics'] = p0_metric_groups['anomaly']
    results['p0_metric_summaries'] = p0_metric_summaries
    results['test_selection_score'] = test_selection_score

    sample_diagnostics = build_sample_diagnostics(results, all_metrics, test_idx, cluster_ids=test_cluster_ids)
    main_sample_mask = ~np.isin(test_idx, np.asarray(hp.anomaly_global_indices, dtype=np.int64))
    tail_diagnostics = compute_tail_diagnostics(
        sample_diagnostics,
        hard_k=hp.hardest_k,
        candidate_mask=main_sample_mask,
    )
    hardest_order = tail_diagnostics['hardest_order']
    easiest_order = np.argsort(sample_diagnostics['composite'])[::-1]
    worst_top_indices = hardest_order[:hp.hardest_k]
    worst_top_metric_summary = summarize_metric_group(
        slice_metric_dict_by_indices(all_metrics, worst_top_indices)
    )
    save_sample_diagnostics_csv(
        sample_diagnostics,
        os.path.join(experiment_dir, 'sample_diagnostics.csv'),
    )
    print_and_save_evaluation_report(
        save_path=os.path.join(experiment_dir, 'evaluation_summary.txt'),
        group_summaries=p0_metric_summaries,
        cluster_summaries=cluster_metric_summaries,
        worst_top_summary=worst_top_metric_summary,
        sample_diagnostics=sample_diagnostics,
        worst_order=hardest_order,
        tail_diagnostics=tail_diagnostics,
        selection_score=test_selection_score,
        top_k=hp.hardest_k,
    )
    results['sample_diagnostics'] = sample_diagnostics
    results['tail_diagnostics'] = tail_diagnostics
    results['hardest_order'] = hardest_order
    results['easiest_order'] = easiest_order

    model_diagnostics_summary = summarize_model_diagnostics(results)
    results['model_diagnostics_summary'] = model_diagnostics_summary
    save_model_diagnostics_summary(
        model_diagnostics_summary,
        os.path.join(experiment_dir, 'model_diagnostics_summary.txt'),
    )
    parameter_diagnostics = _summarize_branch_b_parameter_stats(model)
    _save_parameter_diagnostics(
        parameter_diagnostics,
        os.path.join(experiment_dir, 'parameter_diagnostics.txt'),
    )
    if hp.enable_model_diagnostics:
        save_model_diagnostics_csv(
            results,
            test_idx,
            os.path.join(experiment_dir, 'model_diagnostics_per_sample.csv'),
        )

    print('\nTest Results:')
    print(f"  Inter-story Drift correlation: {np.mean(results['inter_u_correlations']):.4f}")
    print(f"  Inter-story Drift R2: {np.mean(all_metrics['inter_u_r2']):.4f} (min: {np.min(all_metrics['inter_u_r2']):.4f})")
    print(f"  Inter-story Drift RMSE: {np.mean(all_metrics['inter_u_rmse']):.4f}")
    print(f"  Inter-story Drift Composite: {np.mean(all_metrics['inter_u_composite']):.4f}")
    print(f"  Inter-story Velocity correlation: {np.mean(results['inter_v_correlations']):.4f}")
    print(f"  Inter-story Velocity R2: {np.mean(all_metrics['inter_v_r2']):.4f} (min: {np.min(all_metrics['inter_v_r2']):.4f})")
    print(f"  Inter-story Velocity RMSE: {np.mean(all_metrics['inter_v_rmse']):.4f}")
    print(f"  Inter-story Velocity Composite: {np.mean(all_metrics['inter_v_composite']):.4f}")

    additional_info = {
        'model_mode': 'dual_u_v_shared_stem',
        'use_integration_pathway': hp.use_integration_pathway,
        'integration_method': hp.integration_method,
        'hard_cluster_loss_weight': hp.hard_cluster_loss_weight,
        'famo_enabled': hp.use_famo,
        'target_normalization': 'none',
        'trainable_parameters': trainable_params,
        'final_train_loss': history['train_loss'][-1],
        'best_val_loss': best_val_loss,
        'best_val_select_score': best_val_select_score,
        'best_val_main_overall_score': best_val_selection_score_parts.get('main_overall_score', 'N/A'),
        'best_val_hard_cluster_score': best_val_selection_score_parts.get('hard_cluster_score', 'N/A'),
        'best_val_hardest_k_score': best_val_selection_score_parts.get('hardest_k_score', 'N/A'),
        'selected_checkpoint': selected_checkpoint_tag,
        'selected_checkpoint_path': selected_checkpoint_path if selected_checkpoint_path is not None else 'N/A',
        'avg_epoch_time_s': float(np.mean(epoch_durations)),
        'mean_u_corr': np.mean(results['inter_u_correlations']),
        'mean_u_r2': np.mean(all_metrics['inter_u_r2']),
        'mean_u_rmse': np.mean(all_metrics['inter_u_rmse']),
        'mean_u_composite': np.mean(all_metrics['inter_u_composite']),
        'mean_v_corr': np.mean(results['inter_v_correlations']),
        'mean_v_r2': np.mean(all_metrics['inter_v_r2']),
        'mean_v_rmse': np.mean(all_metrics['inter_v_rmse']),
        'mean_v_composite': np.mean(all_metrics['inter_v_composite']),
        'main_mean_composite': p0_metric_summaries['main']['inter_u_composite_mean'],
        'main_mean_u_v_composite': p0_metric_summaries['main']['mean_u_v_composite_mean'],
        'anomaly_mean_composite': p0_metric_summaries['anomaly']['inter_u_composite_mean'],
        'anomaly_mean_u_v_composite': p0_metric_summaries['anomaly']['mean_u_v_composite_mean'],
        'full_mean_composite': p0_metric_summaries['full']['inter_u_composite_mean'],
        'full_mean_u_v_composite': p0_metric_summaries['full']['mean_u_v_composite_mean'],
        'test_score_select': test_selection_score['score'],
        'test_selection_metric': test_selection_score.get('selection_metric', 'N/A'),
        'corr_p5': tail_diagnostics['corr_p5'],
        'r2_p5': tail_diagnostics['r2_p5'],
        'rmse_p95': tail_diagnostics['rmse_p95'],
        'composite_p5': tail_diagnostics['composite_p5'],
        'hardest10_mean_r2': tail_diagnostics['hardest_k_mean_r2'],
        'hardest10_mean_composite': tail_diagnostics['hardest_k_mean_composite'],
        'num_parameters': total_params,
    }
    additional_info[f'input_abs_p{hp.normalization_percentile:.0f}_scale'] = float(normalizer['input_scale'])
    if model_diagnostics_summary:
        additional_info.update(model_diagnostics_summary)
    if parameter_diagnostics:
        additional_info['response_branch_param_l2'] = parameter_diagnostics.get('response_branch', {}).get('l2_norm', 'N/A')
        additional_info['integration_pathway_param_l2'] = parameter_diagnostics.get('integration_pathway', {}).get('l2_norm', 'N/A')
    context_residual_alphas = _get_context_residual_alphas(model)
    print(
        f"Context residual alphas: "
        f"alpha_v={context_residual_alphas['alpha_v']:.6f}, "
        f"alpha_u={context_residual_alphas['alpha_u']:.6f}"
    )
    additional_info['context_residual_alpha_v'] = context_residual_alphas['alpha_v']
    additional_info['context_residual_alpha_u'] = context_residual_alphas['alpha_u']
    if famo is not None:
        additional_info['famo_final_weights'] = famo.get_weights()
    hp.save_to_txt(os.path.join(experiment_dir, 'hyperparameters.txt'), additional_info)

    fig1 = plot_training_history(history)
    fig1.savefig(os.path.join(experiment_dir, 'training_history.png'), dpi=150)
    plt.close(fig1)

    fig2 = plot_gradient_history(history)
    fig2.savefig(os.path.join(experiment_dir, 'gradient_history.png'), dpi=150)
    plt.close(fig2)

    fig3 = plot_correlation_histogram(results)
    fig3.savefig(os.path.join(experiment_dir, 'correlation_histogram.png'), dpi=150)
    plt.close(fig3)

    fig4 = plot_metrics_overview(all_metrics)
    fig4.savefig(os.path.join(experiment_dir, 'metrics_overview.png'), dpi=150)
    plt.close(fig4)

    saved_prediction_plots = save_ranked_prediction_plots(
        results=results,
        composite_scores=sample_diagnostics['composite'],
        time_axis=data['time'],
        global_indices=test_idx,
        experiment_dir=experiment_dir,
        best_top_k=3,
        worst_top_k=10,
        raw_ag=X_raw[test_idx],
        ranking_indices=hardest_order,
        integration_method=hp.integration_method,
    )

    print(f'\nOutputs saved to: {experiment_dir}')
    print('  Files:')
    print('    - metrics_overview.png')
    print('    - evaluation_summary.txt')
    print('    - gradient_history.png')
    print('    - sample_diagnostics.csv')
    if hp.enable_model_diagnostics:
        print('    - model_diagnostics_summary.txt')
        print('    - model_diagnostics_per_sample.csv')
    print('    - parameter_diagnostics.txt')
    print(f"    - best top3 prediction plots: {len(saved_prediction_plots['best'])}")
    print(f"    - worst top10 prediction plots: {len(saved_prediction_plots['worst'])}")

    return model, history, results, hp


if __name__ == '__main__':
    model, history, results, hp = main()
