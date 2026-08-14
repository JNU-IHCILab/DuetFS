function options = duetfs_defaults()
%DUETFS_DEFAULTS Fixed model and solver settings for the public DuetFS code.
%
% Model parameters follow Eq. (13) in the paper:
%   lambda1     - l2,1 sparsity regularization on W
%   lambda2     - reliability-aware fuzzy graph regularization
%   lambda3     - bipolar semantic consistency loss
%   lambda4_pos - positive label-correlation regularization
%   lambda4_neg - negative label-correlation regularization
%   lambda_u    - l2 regularization on u

options = struct();

% Fixed model parameters used by demo_duetfs.m.
options.lambda1 = 1e-2;
options.lambda2 = 1e-1;
options.lambda3 = 1e1;
options.lambda4_pos = 1;
options.lambda4_neg = 1e-1;
options.lambda_u = 1e-2;

% Graph construction. The exact graph matches Eqs. (2)--(4).
% The optional knn mode is the sparse large-scale approximation.
options.graph_mode = 'exact';
options.num_neighbors = 10;

% Alternating optimization settings from the paper and supplement.
options.max_outer_iterations = 50;
options.outer_tolerance = 1e-5;
options.max_inner_iterations = 20;
options.inner_tolerance = 1e-5;
options.initial_step_D = 1;
options.initial_step_u = 1;
options.backtracking_factor = 0.5;
options.max_line_search_iterations = 50;

% Numerical safeguards and deterministic initialization settings.
options.reweighting_epsilon = 1e-6;
options.beta_epsilon = 1e-12;
options.initialization_ridge = 1;
options.linear_system_jitter = 1e-10;

options.verbose = false;
end
