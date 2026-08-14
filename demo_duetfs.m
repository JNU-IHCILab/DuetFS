clear;
clc;

project_root = fileparts(mfilename('fullpath'));
addpath(fullfile(project_root, 'src'));

example = load(fullfile(project_root, 'data', 'example_data.mat'));

% Y_train_incomplete uses +1/-1 for observed labels and 0 for all labels
% of an unlabeled training sample. Exactly 10% of training rows are labeled.
options = duetfs_defaults();

[feature_ranking, feature_scores, model] = duetfs( ...
    example.X_train, example.Y_train_incomplete, options);

ranking_position = (1:numel(feature_ranking))';
ranking_table = table(ranking_position, feature_ranking, ...
    feature_scores(feature_ranking), ...
    'VariableNames', {'Rank', 'FeatureIndex', 'FeatureScore'});
disp(ranking_table);

% example.Y_test is included only to make the train/test split explicit.
% It is never passed to duetfs and no downstream classifier is run.
