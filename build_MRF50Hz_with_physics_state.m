function build_MRF50Hz_with_physics_state(input_path, output_path)
% Build MRF50_normal.mat by adding normalized-ag physics-state time features and cluster metrics.
%
% Outputs added to the original MRF50Hz_clustered_split dataset:
%   physics_state_tf: [N, T, 7]
%       f1 = log1p(cumsum(|ag|))
%       f2 = running_max(ema_causal(|ag|, alpha=0.3))
%       f3 = normalized time since latest running peak of smoothed |ag|, divided by 50s
%       f4 = log1p(cumsum(ag^2))
%       f5 = ema_causal(|ag|, alpha=0.04)
%       f6 = f5 / (f2 + eps)
%       f7 = cumsum(ag^2) / cumsum(ag^2)[T]
%   cluster_metric_features: [N, 7]
%       [pga_mean, arias_mean, sa_t1_mean, centroid_freq_mean,
%        dominant_band_freq_mean, d5_95_mean, avgsa_mean]
%   tail_mask_tf: [N, T], true where energy_progress > 0.85

if nargin < 1 || isempty(input_path)
    input_path = fullfile('data1', 'MRF50Hz_clustered_split.mat');
end
if nargin < 2 || isempty(output_path)
    output_path = fullfile('data1', 'MRF50_normal.mat');
end

dt = 0.02;
eps_value = 1e-6;
normalization_percentile = 95.0;
ema_alpha = 0.04;
peak_smooth_alpha = 0.3;
f1_hz = 1.02;
t1 = 1.0 / f1_hz;
damping_ratio = 0.05;
avgsa_periods = linspace(0.2 * t1, 1.5 * t1, 20);

fprintf('Loading source dataset: %s\n', input_path);
S = load(input_path);
if ~isfield(S, 'input_tf')
    error('Input dataset must contain input_tf.');
end

ag_all = double(S.input_tf);
if ndims(ag_all) ~= 2
    error('input_tf must be a 2-D matrix [N, T].');
end

[n_samples, n_steps] = size(ag_all);
fprintf('Computing physics-state features for %d samples, %d steps...\n', n_samples, n_steps);

input_scale = compute_input_scale_from_train(ag_all, S, normalization_percentile, eps_value);
ag_norm_all = ag_all / input_scale;
fprintf('Input normalization: train |ag| p%.0f = %.6f\n', normalization_percentile, input_scale);

S.physics_state_tf = compute_physics_state_features( ...
    ag_norm_all, dt, eps_value, ema_alpha, peak_smooth_alpha);
S.physics_state_feature_names = { ...
    'f1_log1p_cumsum_abs_ag', ...
    'f2_running_max_abs_ag', ...
    'f3_time_since_peak_abs_ag_over_50s', ...
    'f4_log1p_cumsum_ag2', ...
    'f5_ema_abs_ag_alpha_0p04', ...
    'f6_ema_over_running_max', ...
    'f7_normalized_cumsum_ag2'};
S.energy_progress_tf = S.physics_state_tf(:, :, 7);
S.tail_mask_tf = S.energy_progress_tf > 0.85;
S.tail_mask_threshold = 0.85;

fprintf('Computing cluster metric features...\n');
cluster_metrics = compute_cluster_metric_features( ...
    ag_all, dt, t1, damping_ratio, avgsa_periods);

S.pga_mean = cluster_metrics(:, 1);
S.arias_mean = cluster_metrics(:, 2);
S.sa_t1_mean = cluster_metrics(:, 3);
S.centroid_freq_mean = cluster_metrics(:, 4);
S.dominant_band_freq_mean = cluster_metrics(:, 5);
S.d5_95_mean = cluster_metrics(:, 6);
S.avgsa_mean = cluster_metrics(:, 7);
S.cluster_metric_features = cluster_metrics;
S.cluster_metric_feature_names = { ...
    'pga_mean', ...
    'arias_mean', ...
    'sa_t1_mean', ...
    'centroid_freq_mean', ...
    'dominant_band_freq_mean', ...
    'd5_95_mean', ...
    'avgsa_mean'};

S.physics_state_dt = dt;
S.physics_state_eps = eps_value;
S.physics_state_input_scale = input_scale;
S.physics_state_input_normalization_percentile = normalization_percentile;
S.physics_state_input_normalization_source = 'train_abs_peak_percentile';
S.physics_state_f3_scale_seconds = 50.0;
S.physics_state_ema_alpha = ema_alpha;
S.physics_state_peak_smooth_alpha = peak_smooth_alpha;
S.cluster_metric_t1_sec = t1;
S.cluster_metric_damping_ratio = damping_ratio;
S.cluster_metric_avgsa_periods = avgsa_periods;

fprintf('Saving merged dataset: %s\n', output_path);
save(output_path, '-struct', 'S', '-v7.3');
fprintf('Done.\n');
end


function input_scale = compute_input_scale_from_train(ag_all, S, percentile, eps_value)
n_samples = size(ag_all, 1);
if isfield(S, 'trainInd')
    train_idx = double(S.trainInd(:));
    train_idx = train_idx(isfinite(train_idx));
    if isempty(train_idx)
        error('trainInd is empty.');
    end
    if min(train_idx) == 0
        train_idx = train_idx + 1;
    end
    train_idx = round(train_idx);
    train_idx = train_idx(train_idx >= 1 & train_idx <= n_samples);
    if isempty(train_idx)
        error('trainInd contains no valid sample indices.');
    end
else
    warning('trainInd not found. Falling back to all samples for input normalization.');
    train_idx = (1:n_samples)';
end

input_peak = max(abs(ag_all(train_idx, :)), [], 2);
input_scale = percentile_linear(input_peak, percentile);
input_scale = max(input_scale, eps_value);
end


function value = percentile_linear(x, percentile)
x = sort(double(x(:)));
n = numel(x);
if n == 0
    value = 0.0;
    return;
end
rank = 1.0 + (n - 1.0) * percentile / 100.0;
lo = floor(rank);
hi = ceil(rank);
if lo == hi
    value = x(lo);
else
    weight = rank - lo;
    value = (1.0 - weight) * x(lo) + weight * x(hi);
end
end


function feats = compute_physics_state_features(ag_all, dt, eps_value, ema_alpha, peak_smooth_alpha)
[n_samples, n_steps] = size(ag_all);
abs_ag = abs(ag_all);
sq_ag = ag_all .^ 2;

f1 = log1p(cumsum(abs_ag, 2));

abs_ag_smooth = ema_causal_matrix(abs_ag, peak_smooth_alpha);
f2 = cummax(abs_ag_smooth, 2);

pos = repmat(1:n_steps, n_samples, 1);
is_new_peak = abs_ag_smooth >= (f2 - eps_value);
last_peak_pos = pos;
last_peak_pos(~is_new_peak) = -inf;
last_peak_pos = cummax(last_peak_pos, 2);
f3 = max((pos - last_peak_pos) * dt, 0.0);
f3 = min(f3, 50.0);
f3 = f3 / 50.0;

cum_energy = cumsum(sq_ag, 2);
f4 = log1p(cum_energy);

f5 = ema_causal_matrix(abs_ag, ema_alpha);

f6 = f5 ./ (f2 + eps_value);
head_steps = min(5, n_steps);
f6(:, 1:head_steps) = 1.0;

total_energy = max(cum_energy(:, end), eps_value);
f7 = cum_energy ./ total_energy;

feats = zeros(n_samples, n_steps, 7);
feats(:, :, 1) = f1;
feats(:, :, 2) = f2;
feats(:, :, 3) = f3;
feats(:, :, 4) = f4;
feats(:, :, 5) = f5;
feats(:, :, 6) = f6;
feats(:, :, 7) = f7;
end


function out = ema_causal_matrix(x, alpha)
out = zeros(size(x));
out(:, 1) = x(:, 1);
for t = 2:size(x, 2)
    out(:, t) = alpha * x(:, t) + (1.0 - alpha) * out(:, t - 1);
end
end


function cluster_metrics = compute_cluster_metric_features(ag_all, dt, t1, damping_ratio, avgsa_periods)
[n_samples, ~] = size(ag_all);
cluster_metrics = zeros(n_samples, 7);

for i = 1:n_samples
    ag = ag_all(i, :);
    [centroid_freq, dominant_band_freq] = spectrum_shape_metrics(ag, dt);
    [d5_95, arias_intensity] = duration_and_arias(ag, dt);
    sa_t1 = newmark_pseudo_spectral_accel(ag, dt, t1, damping_ratio);
    avgsa_values = zeros(1, numel(avgsa_periods));

    for j = 1:numel(avgsa_periods)
        avgsa_values(j) = newmark_pseudo_spectral_accel( ...
            ag, dt, avgsa_periods(j), damping_ratio);
    end

    cluster_metrics(i, :) = [ ...
        max(abs(ag)), ...
        arias_intensity, ...
        sa_t1, ...
        centroid_freq, ...
        dominant_band_freq, ...
        d5_95, ...
        mean(avgsa_values)];
end
end


function [d5_95, arias_intensity] = duration_and_arias(ag, dt)
energy = cumsum(ag .^ 2) * dt;
arias_intensity = energy(end);
if arias_intensity <= 0
    d5_95 = 0.0;
    return;
end

ratio = energy / arias_intensity;
n_steps = numel(ag);
time = (0:n_steps - 1) * dt;
t5 = first_crossing_time(time, ratio, 0.05);
t95 = first_crossing_time(time, ratio, 0.95);
d5_95 = max(t95 - t5, 0.0);
end


function t_cross = first_crossing_time(time, ratio, target)
idx = find(ratio >= target, 1, 'first');
if isempty(idx)
    t_cross = time(end);
elseif idx == 1
    t_cross = time(1);
else
    x0 = ratio(idx - 1);
    x1 = ratio(idx);
    if abs(x1 - x0) < eps
        t_cross = time(idx);
    else
        w = (target - x0) / (x1 - x0);
        t_cross = time(idx - 1) + w * (time(idx) - time(idx - 1));
    end
end
end


function [centroid_freq, dominant_band_freq] = spectrum_shape_metrics(ag, dt)
n_steps = numel(ag);
fs = 1.0 / dt;
y = fft(ag(:));
n_keep = floor(n_steps / 2) + 1;
freq = (0:n_keep - 1)' * fs / n_steps;
power = abs(y(1:n_keep)).^2 / n_steps;

mask = (freq > 0) & (freq <= 20.0);
freq = freq(mask);
power = power(mask);

power_sum = sum(power);
if power_sum <= 0
    centroid_freq = 0.0;
    dominant_band_freq = 0.0;
    return;
end

centroid_freq = sum(freq .* power) / power_sum;

n_top = max(1, ceil(0.2 * numel(power)));
[~, order] = sort(power, 'descend');
top_idx = order(1:n_top);
top_power = power(top_idx);
top_power_sum = sum(top_power);
if top_power_sum <= 0
    dominant_band_freq = 0.0;
else
    dominant_band_freq = sum(freq(top_idx) .* top_power) / top_power_sum;
end
end


function psa = newmark_pseudo_spectral_accel(acc, dt, period, damping)
gamma = 0.5;
beta = 0.25;
acc = acc(:);
n_steps = numel(acc);

wn = 2.0 * pi / max(period, 1e-6);
m = 1.0;
k = wn ^ 2 * m;
c = 2.0 * damping * wn * m;

a0 = 1.0 / (beta * dt ^ 2);
a1 = gamma / (beta * dt);
a2 = 1.0 / (beta * dt);
a3 = 1.0 / (2.0 * beta) - 1.0;
a4 = gamma / beta - 1.0;
a5 = dt * (gamma / (2.0 * beta) - 1.0);
keff = k + a0 * m + a1 * c;

u = zeros(n_steps, 1);
v = zeros(n_steps, 1);
a_rel = zeros(n_steps, 1);
a_rel(1) = -acc(1);

for j = 2:n_steps
    p_eff = ...
        -acc(j) ...
        + m * (a0 * u(j - 1) + a2 * v(j - 1) + a3 * a_rel(j - 1)) ...
        + c * (a1 * u(j - 1) + a4 * v(j - 1) + a5 * a_rel(j - 1));
    u(j) = p_eff / keff;
    a_rel(j) = a0 * (u(j) - u(j - 1)) - a2 * v(j - 1) - a3 * a_rel(j - 1);
    v(j) = v(j - 1) + dt * ((1.0 - gamma) * a_rel(j - 1) + gamma * a_rel(j));
end

psa = max(abs(u)) * wn ^ 2;
end
