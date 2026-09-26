"""Per-model hyperparameters. Kept as plain dicts, not a config framework — three models, no need for more machinery."""

FFNN_CONFIG = {
    "batch_size": 256,
    "epochs": 15,
    "lr": 1e-3,
    "optimizer": "adam",
    "dropout": 0.3,
}

LSTM_CONFIG = {
    "embedding_dim": 100,
    "hidden_dim": 128,
    "batch_size": 128,
    "epochs": 8,
    "lr": 1e-3,
    "optimizer": "adam",
    "dropout": 0.3,
}

GRU_CONFIG = {
    "embedding_dim": 100,
    "hidden_dim": 128,
    "batch_size": 128,
    "epochs": 8,
    "lr": 1e-3,
    "optimizer": "adam",
    "dropout": 0.3,
}

# Optimizer ablation (docs/training_and_optimization.md's existing stated objective),
# run on the FFNN baseline only — see nlp/training/train.py --optimizer_ablation.
OPTIMIZER_ABLATION_LRS = {
    "sgd": 1e-2,
    "rmsprop": 1e-3,
    "adam": 1e-3,
}

MULTI_TASK_LOSS_WEIGHTS = {"w_dept": 0.7, "w_urgency": 0.3}

EARLY_STOPPING_PATIENCE = 3  # epochs without val macro-F1 improvement before stopping
