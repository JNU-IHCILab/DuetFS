function [feature_ranking, feature_scores, model] = duetfs(X, Y, options)
%DUETFS Dual fuzzy modeling for semi-supervised multi-label feature selection.
%
%   [RANKING, SCORES, MODEL] = DUETFS(X, Y) learns a projection matrix W
%   from training features X (n-by-d) and an incomplete label matrix Y
%   (n-by-c). Observed labels must be +1 or -1 and unobserved entries must
%   be 0. RANKING contains feature indices in descending importance order;
%   SCORES contains the l2 row norm of W in original feature order.
%
%   This function performs feature selection only. It does not accept or
%   inspect test data and it does not run a downstream classifier.

if nargin < 3 || isempty(options)
    options = struct();
end

[X, Y, options] = validate_inputs(X, Y, options);
[n, d] = size(X);
c = size(Y, 2);

[C_pos, C_neg, L_pos, Q_neg] = build_signed_label_graphs(Y);
Beta = build_imbalance_weights(Y, options.beta_epsilon);
Kappa = build_base_affinity(X, options);

[W, D, u] = initialize_variables(X, Y, options.initialization_ridge);
[sigma, ~, L_g] = fuzzy_graph_from_u(X, u, Kappa);

initial_objective = full_objective(X, Y, W, D, u, sigma, L_g, ...
    L_pos, Q_neg, Beta, options);
if ~isfinite(initial_objective)
    error('duetfs:NonfiniteInitialization', ...
        'The initial objective is not finite. Check the input scale.');
end

objective_history = nan(options.max_outer_iterations + 1, 1);
objective_history(1) = initial_objective;
d_inner_iterations = zeros(options.max_outer_iterations, 1);
d_step_sizes = zeros(options.max_outer_iterations, 1);
u_step_sizes = zeros(options.max_outer_iterations, 1);

previous_objective = initial_objective;
converged = false;
completed_iterations = 0;

if options.verbose
    fprintf('DuetFS: n=%d, d=%d, c=%d, graph=%s\n', ...
        n, d, c, options.graph_mode);
    fprintf('Initial objective: %.12e\n', initial_objective);
end

for outer_iteration = 1:options.max_outer_iterations

    row_norms = sqrt(sum(W.^2, 2));
    g = 1 ./ (2 * row_norms + options.reweighting_epsilon);
    G = spdiags(g, 0, d, d);

    weighted_X = bsxfun(@times, X, sigma);
    A = X' * weighted_X + options.lambda1 * G;
    A = 0.5 * (A + A');
    A = A + options.linear_system_jitter * speye(d);
    B = X' * bsxfun(@times, D, sigma);
    W_candidate = A \ B;
    if any(~isfinite(W_candidate(:)))
        W_candidate = pinv(full(A)) * B;
    end
    if any(~isfinite(W_candidate(:)))
        error('duetfs:WUpdateFailed', ...
            'The W update produced nonfinite values.');
    end
    W = W_candidate;

    XW = X * W;
    accepted_d_step = 0;
    for inner_iteration = 1:options.max_inner_iterations
        gradient_D = d_gradient(XW, Y, D, sigma, L_g, L_pos, ...
            Q_neg, Beta, options);
        current_d_objective = d_objective(XW, Y, D, sigma, L_g, ...
            L_pos, Q_neg, Beta, options);

        step_D = options.initial_step_D;
        D_old = D;
        accepted = false;
        for line_search_iteration = 1:options.max_line_search_iterations
            D_candidate = min(1, max(-1, D_old - step_D * gradient_D));
            delta_D = D_candidate - D_old;
            candidate_d_objective = d_objective(XW, Y, D_candidate, ...
                sigma, L_g, L_pos, Q_neg, Beta, options);
            descent_bound = current_d_objective ...
                - sum(delta_D(:).^2) / (2 * step_D);
            numerical_slack = 1e-12 * max(1, abs(current_d_objective));
            if candidate_d_objective <= descent_bound + numerical_slack
                D = D_candidate;
                accepted = true;
                accepted_d_step = step_D;
                break;
            end
            step_D = step_D * options.backtracking_factor;
        end

        if ~accepted
            D = D_old;
            break;
        end

        relative_d_change = norm(D - D_old, 'fro') ...
            / max(1, norm(D_old, 'fro'));
        if relative_d_change < options.inner_tolerance
            break;
        end
    end
    d_inner_iterations(outer_iteration) = inner_iteration;
    d_step_sizes(outer_iteration) = accepted_d_step;

    residual = X * W - D;
    row_error = sum(residual.^2, 2);
    pair_energy = label_pair_energy(D, Kappa);
    neighbor_energy = pair_energy * sigma;
    gradient_u = X' * (sigma .* (1 - sigma) ...
        .* (row_error + options.lambda2 * neighbor_energy)) ...
        + options.lambda_u * u;

    current_u_objective = u_objective(u, X, row_error, ...
        pair_energy, options);
    step_u = options.initial_step_u;
    u_old = u;
    accepted_u_step = 0;
    for line_search_iteration = 1:options.max_line_search_iterations
        u_candidate = u_old - step_u * gradient_u;
        candidate_u_objective = u_objective(u_candidate, X, row_error, ...
            pair_energy, options);
        delta_u = u_candidate - u_old;
        descent_bound = current_u_objective ...
            - sum(delta_u.^2) / (2 * step_u);
        numerical_slack = 1e-12 * max(1, abs(current_u_objective));
        if candidate_u_objective <= descent_bound + numerical_slack
            u = u_candidate;
            accepted_u_step = step_u;
            break;
        end
        step_u = step_u * options.backtracking_factor;
    end
    u_step_sizes(outer_iteration) = accepted_u_step;

    [sigma, ~, L_g] = fuzzy_graph_from_u(X, u, Kappa);
    current_objective = full_objective(X, Y, W, D, u, sigma, L_g, ...
        L_pos, Q_neg, Beta, options);
    if ~isfinite(current_objective)
        error('duetfs:NonfiniteObjective', ...
            'The objective became nonfinite at outer iteration %d.', ...
            outer_iteration);
    end

    objective_history(outer_iteration + 1) = current_objective;
    relative_change = abs(previous_objective - current_objective) ...
        / max(1, abs(previous_objective));
    completed_iterations = outer_iteration;

    if options.verbose
        fprintf('Iteration %3d: objective=%.12e, relative change=%.3e\n', ...
            outer_iteration, current_objective, relative_change);
    end

    if relative_change < options.outer_tolerance
        converged = true;
        break;
    end
    previous_objective = current_objective;
end

feature_scores = sqrt(sum(W.^2, 2));
[~, feature_ranking] = sort(feature_scores, 'descend');

info = struct();
info.converged = converged;
info.iterations = completed_iterations;
info.objective_history = objective_history(1:completed_iterations + 1);
info.d_inner_iterations = d_inner_iterations(1:completed_iterations);
info.d_step_sizes = d_step_sizes(1:completed_iterations);
info.u_step_sizes = u_step_sizes(1:completed_iterations);

model = struct();
model.W = W;
model.D = D;
model.u = u;
model.sigma = sigma;
model.C_pos = C_pos;
model.C_neg = C_neg;
model.L_pos = L_pos;
model.Q_neg = Q_neg;
model.feature_scores = feature_scores;
model.options = options;
model.info = info;

end

function [X, Y, options] = validate_inputs(X, Y, options)
if ~isnumeric(X) || ~isreal(X) || ~ismatrix(X) || isempty(X)
    error('duetfs:InvalidX', 'X must be a nonempty real numeric matrix.');
end
if ~isnumeric(Y) || ~isreal(Y) || ~ismatrix(Y) || isempty(Y)
    error('duetfs:InvalidY', 'Y must be a nonempty real numeric matrix.');
end
if size(X, 1) ~= size(Y, 1)
    error('duetfs:DimensionMismatch', ...
        'X and Y must contain the same number of rows.');
end
if size(X, 1) < 2
    error('duetfs:TooFewSamples', 'At least two training samples are required.');
end
if issparse(X)
    x_values = nonzeros(X);
else
    x_values = X(:);
end
if any(~isfinite(x_values))
    error('duetfs:NonfiniteX', 'X must not contain NaN or Inf values.');
end
if issparse(Y)
    y_values = nonzeros(Y);
else
    y_values = Y(:);
end
if any(~isfinite(y_values)) || any(~ismember(y_values, [-1; 0; 1]))
    error('duetfs:InvalidLabels', ...
        'Observed entries of Y must be +1 or -1; missing entries must be 0.');
end
if nnz(Y) == 0
    error('duetfs:NoObservedLabels', ...
        'Y must contain at least one observed label.');
end
if ~isstruct(options) || ~isscalar(options)
    error('duetfs:InvalidOptions', 'options must be a scalar structure.');
end

defaults = duetfs_defaults();
provided_fields = fieldnames(options);
default_fields = fieldnames(defaults);
unknown_fields = setdiff(provided_fields, default_fields);
if ~isempty(unknown_fields)
    error('duetfs:UnknownOption', 'Unknown option: %s', unknown_fields{1});
end
for field_index = 1:numel(provided_fields)
    field_name = provided_fields{field_index};
    defaults.(field_name) = options.(field_name);
end
options = defaults;

nonnegative_fields = {'lambda1', 'lambda2', 'lambda3', ...
    'lambda4_pos', 'lambda4_neg', 'lambda_u', ...
    'reweighting_epsilon', 'beta_epsilon', ...
    'initialization_ridge', 'linear_system_jitter'};
for field_index = 1:numel(nonnegative_fields)
    value = options.(nonnegative_fields{field_index});
    if ~isnumeric(value) || ~isreal(value) || ~isscalar(value) ...
            || ~isfinite(value) || value < 0
        error('duetfs:InvalidOptionValue', ...
            '%s must be a finite nonnegative scalar.', ...
            nonnegative_fields{field_index});
    end
end

positive_integer_fields = {'num_neighbors', 'max_outer_iterations', ...
    'max_inner_iterations', 'max_line_search_iterations'};
for field_index = 1:numel(positive_integer_fields)
    value = options.(positive_integer_fields{field_index});
    if ~isnumeric(value) || ~isreal(value) || ~isscalar(value) ...
            || ~isfinite(value) || value < 1 || value ~= floor(value)
        error('duetfs:InvalidOptionValue', ...
            '%s must be a positive integer.', ...
            positive_integer_fields{field_index});
    end
end

positive_fields = {'outer_tolerance', 'inner_tolerance', ...
    'initial_step_D', 'initial_step_u'};
for field_index = 1:numel(positive_fields)
    value = options.(positive_fields{field_index});
    if ~isnumeric(value) || ~isreal(value) || ~isscalar(value) ...
            || ~isfinite(value) || value <= 0
        error('duetfs:InvalidOptionValue', ...
            '%s must be a finite positive scalar.', ...
            positive_fields{field_index});
    end
end
if ~isnumeric(options.backtracking_factor) ...
        || ~isscalar(options.backtracking_factor) ...
        || ~isfinite(options.backtracking_factor) ...
        || options.backtracking_factor <= 0 ...
        || options.backtracking_factor >= 1
    error('duetfs:InvalidOptionValue', ...
        'backtracking_factor must lie strictly between 0 and 1.');
end
if ~(islogical(options.verbose) && isscalar(options.verbose)) ...
        && ~(isnumeric(options.verbose) && isscalar(options.verbose) ...
        && isfinite(options.verbose) && ismember(options.verbose, [0, 1]))
    error('duetfs:InvalidOptionValue', ...
        'verbose must be a logical scalar.');
end
options.verbose = logical(options.verbose);

if isstring(options.graph_mode)
    if ~isscalar(options.graph_mode)
        error('duetfs:InvalidGraphMode', ...
            'graph_mode must be ''exact'' or ''knn''.');
    end
    options.graph_mode = char(options.graph_mode);
end
if ~ischar(options.graph_mode) ...
        || ~ismember(lower(options.graph_mode), {'exact', 'knn'})
    error('duetfs:InvalidGraphMode', ...
        'graph_mode must be ''exact'' or ''knn''.');
end
options.graph_mode = lower(options.graph_mode);
if strcmp(options.graph_mode, 'knn') ...
        && options.num_neighbors >= size(X, 1)
    error('duetfs:InvalidNeighborCount', ...
        'num_neighbors must be smaller than the number of samples.');
end

X = double(X);
Y = double(Y);
end

function [W, D, u] = initialize_variables(X, Y, ridge)
[~, d] = size(X);
c = size(Y, 2);
W = zeros(d, c);
identity_d = speye(d);
for label_index = 1:c
    observed = Y(:, label_index) ~= 0;
    if any(observed)
        X_observed = X(observed, :);
        y_observed = Y(observed, label_index);
        A = X_observed' * X_observed + ridge * identity_d;
        W(:, label_index) = A \ (X_observed' * y_observed);
    end
end
D = min(1, max(-1, X * W));
observed_entries = Y ~= 0;
D(observed_entries) = Y(observed_entries);
u = zeros(d, 1);
end

function Beta = build_imbalance_weights(Y, beta_epsilon)
[n, c] = size(Y);
Beta = zeros(n, c);
Beta(Y == -1) = 1;
for label_index = 1:c
    positive = Y(:, label_index) == 1;
    positive_count = sum(positive);
    if positive_count > 0
        Beta(positive, label_index) = n ...
            / (positive_count + beta_epsilon);
    end
end
end

function [C_pos, C_neg, L_pos, Q_neg] = build_signed_label_graphs(Y)
c = size(Y, 2);
S = zeros(c, c);
for first_label = 1:c
    for second_label = first_label + 1:c
        co_observed = Y(:, first_label) ~= 0 ...
            & Y(:, second_label) ~= 0;
        if any(co_observed)
            first_values = Y(co_observed, first_label);
            second_values = Y(co_observed, second_label);
            denominator = norm(first_values) * norm(second_values);
            if denominator > 0
                correlation = (first_values' * second_values) / denominator;
                S(first_label, second_label) = correlation;
                S(second_label, first_label) = correlation;
            end
        end
    end
end
C_pos = max(S, 0);
C_neg = max(-S, 0);
L_pos = diag(sum(C_pos, 2)) - C_pos;
Q_neg = diag(sum(C_neg, 2)) + C_neg;
end

function Kappa = build_base_affinity(X, options)
n = size(X, 1);
if strcmp(options.graph_mode, 'exact')
    squared_norms = sum(X.^2, 2);
    squared_distances = bsxfun(@plus, squared_norms, squared_norms') ...
        - 2 * (X * X');
    squared_distances = max(squared_distances, 0);
    Kappa = exp(-squared_distances);
    Kappa(1:n+1:end) = 0;
else
    if exist('knnsearch', 'file') ~= 2
        error('duetfs:MissingKnnsearch', ...
            ['graph_mode=''knn'' requires knnsearch from the MATLAB ' ...
             'Statistics and Machine Learning Toolbox.']);
    end
    k = options.num_neighbors;
    [neighbor_indices, neighbor_distances] = knnsearch(X, X, 'K', k + 1);
    neighbor_indices = neighbor_indices(:, 2:end);
    neighbor_distances = neighbor_distances(:, 2:end);
    row_indices = repmat((1:n)', 1, k);
    values = exp(-(neighbor_distances.^2));
    Kappa = sparse(row_indices(:), neighbor_indices(:), values(:), n, n);
    Kappa = Kappa - spdiags(diag(Kappa), 0, n, n);
    Kappa = max(Kappa, Kappa');
end
end

function [sigma, M, L_g] = fuzzy_graph_from_u(X, u, Kappa)
n = size(X, 1);
z = X * u;
z = min(50, max(-50, z));
sigma = 1 ./ (1 + exp(-z));
if issparse(Kappa)
    Sigma = spdiags(sigma, 0, n, n);
    M = Sigma * Kappa * Sigma;
    L_g = spdiags(sum(M, 2), 0, n, n) - M;
else
    M = (sigma * sigma') .* Kappa;
    L_g = diag(sum(M, 2)) - M;
end
end

function gradient = d_gradient(XW, Y, D, sigma, L_g, L_pos, ...
        Q_neg, Beta, options)
gradient = 2 * bsxfun(@times, D - XW, sigma) ...
    + 2 * options.lambda2 * (L_g * D) ...
    + 2 * options.lambda4_pos * (D * L_pos) ...
    + 2 * options.lambda4_neg * (D * Q_neg);
bad_entries = (Y ~= 0) & ((Y .* D) < 1);
if any(bad_entries(:))
    hinge_gradient = zeros(size(D));
    hinge_gradient(bad_entries) = 2 * options.lambda3 ...
        * Beta(bad_entries) .* (D(bad_entries) - Y(bad_entries));
    gradient = gradient + hinge_gradient;
end
end

function value = d_objective(XW, Y, D, sigma, L_g, L_pos, ...
        Q_neg, Beta, options)
residual = XW - D;
fit_term = sum(sigma .* sum(residual.^2, 2));
graph_term = options.lambda2 * sum(sum(D .* (L_g * D)));
hinge = max(0, 1 - Y .* D);
hinge(Y == 0) = 0;
hinge_term = options.lambda3 * sum(Beta(:) .* hinge(:).^2);
positive_term = options.lambda4_pos ...
    * sum(sum((D * L_pos) .* D));
negative_term = options.lambda4_neg ...
    * sum(sum((D * Q_neg) .* D));
value = fit_term + graph_term + hinge_term ...
    + positive_term + negative_term;
end

function pair_energy = label_pair_energy(D, Kappa)
n = size(D, 1);
if issparse(Kappa)
    [row_indices, column_indices, affinity_values] = find(Kappa);
    differences = D(row_indices, :) - D(column_indices, :);
    squared_distances = sum(differences.^2, 2);
    pair_energy = sparse(row_indices, column_indices, ...
        affinity_values .* squared_distances, n, n);
else
    squared_norms = sum(D.^2, 2);
    squared_distances = bsxfun(@plus, squared_norms, squared_norms') ...
        - 2 * (D * D');
    squared_distances = max(squared_distances, 0);
    pair_energy = Kappa .* squared_distances;
end
end

function value = u_objective(u, X, row_error, pair_energy, options)
z = X * u;
z = min(50, max(-50, z));
sigma = 1 ./ (1 + exp(-z));
fit_term = sum(sigma .* row_error);
graph_term = 0.5 * options.lambda2 ...
    * (sigma' * (pair_energy * sigma));
regularization_term = 0.5 * options.lambda_u * (u' * u);
value = fit_term + graph_term + regularization_term;
end

function value = full_objective(X, Y, W, D, u, sigma, L_g, ...
        L_pos, Q_neg, Beta, options)
residual = X * W - D;
fit_term = sum(sigma .* sum(residual.^2, 2));
sparsity_term = options.lambda1 * sum(sqrt(sum(W.^2, 2)));
graph_term = options.lambda2 * sum(sum(D .* (L_g * D)));
hinge = max(0, 1 - Y .* D);
hinge(Y == 0) = 0;
hinge_term = options.lambda3 * sum(Beta(:) .* hinge(:).^2);
positive_term = options.lambda4_pos ...
    * sum(sum((D * L_pos) .* D));
negative_term = options.lambda4_neg ...
    * sum(sum((D * Q_neg) .* D));
u_term = 0.5 * options.lambda_u * (u' * u);
value = fit_term + sparsity_term + graph_term + hinge_term ...
    + positive_term + negative_term + u_term;
end
