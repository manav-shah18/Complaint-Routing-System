"""
Tests that a requested training option actually reaches the model.

Why this file exists
--------------------
`build_model` once accepted `attention_heads` and `pretrained_embeddings` in
its config dict and never passed either to the model constructor. Nothing
failed: the runs trained, logged sensible per-epoch metrics and saved
checkpoints. Two experiments ("+ 4-head attention" and "+ LR schedule")
therefore trained bit-identical models and were about to be written up as
real null results.

A wrong number that looks right is worse than a crash, so these tests check
the object that was actually built rather than the config that was asked for.
"""

import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from server.nlp.model_architecture.attention import AdditiveAttention, MultiHeadAdditiveAttention
from server.nlp.training import config as cfg
from server.nlp.training.train import SAVED_MODELS_DIR, build_model

CPU = torch.device("cpu")
VOCAB_PATH = os.path.join(SAVED_MODELS_DIR, "vocab.json")
PRETRAINED_PATH = os.path.join(SAVED_MODELS_DIR, "pretrained_embeddings.npy")

requires_vocab = pytest.mark.skipif(
    not os.path.exists(VOCAB_PATH),
    reason="No vocab.json - run server.nlp.training.prepare_data first.",
)


def gru_config(**overrides) -> dict:
    return {**cfg.GRU_CONFIG, **overrides}


# ------------------------------------------------------------------ attention

@requires_vocab
def test_single_head_is_the_default():
    model = build_model("gru", gru_config(), multi_task=True, device=CPU)
    assert isinstance(model.attention, AdditiveAttention)


@requires_vocab
def test_multiple_attention_heads_reach_the_model():
    """The regression this file was written for."""
    model = build_model("gru", gru_config(attention_heads=4), multi_task=True, device=CPU)
    assert isinstance(model.attention, MultiHeadAdditiveAttention)
    assert model.attention.num_heads == 4


@requires_vocab
def test_multi_head_model_differs_from_single_head_model():
    """
    A configuration change has to change the parameters. Identical parameter
    counts were the symptom that exposed the silently dropped option.
    """
    single = build_model("gru", gru_config(), multi_task=True, device=CPU)
    multi = build_model("gru", gru_config(attention_heads=4), multi_task=True, device=CPU)

    count = lambda m: sum(p.numel() for p in m.parameters())
    assert count(multi) != count(single)


# ---------------------------------------------------------------- embeddings

@requires_vocab
@pytest.mark.skipif(
    not os.path.exists(PRETRAINED_PATH),
    reason="No pretrained_embeddings.npy - run server.nlp.word_embeddings.pretrained first.",
)
def test_pretrained_vectors_actually_land_in_the_embedding_layer():
    matrix = np.load(PRETRAINED_PATH)
    model = build_model(
        "gru",
        gru_config(pretrained_embeddings=True, embedding_dim=matrix.shape[1]),
        multi_task=True,
        device=CPU,
    )

    weights = model.embedding.weight.detach().cpu().numpy()
    # Row 0 is PAD and is deliberately zeroed; every other row must be copied.
    assert np.allclose(weights[1:], matrix[1:], atol=1e-6)
    assert (weights[0] == 0).all(), "padding_idx row must stay exactly zero"


@requires_vocab
def test_random_init_does_not_match_the_pretrained_matrix():
    """Guards the test above from passing for the wrong reason."""
    if not os.path.exists(PRETRAINED_PATH):
        pytest.skip("No pretrained_embeddings.npy to compare against.")

    matrix = np.load(PRETRAINED_PATH)
    model = build_model("gru", gru_config(embedding_dim=matrix.shape[1]), multi_task=True, device=CPU)
    weights = model.embedding.weight.detach().cpu().numpy()
    assert not np.allclose(weights[1:], matrix[1:], atol=1e-6)


@requires_vocab
def test_pretrained_embeddings_stay_trainable():
    """Pretrained vectors are a starting point, not a frozen constraint."""
    if not os.path.exists(PRETRAINED_PATH):
        pytest.skip("No pretrained_embeddings.npy.")

    matrix = np.load(PRETRAINED_PATH)
    model = build_model(
        "gru",
        gru_config(pretrained_embeddings=True, embedding_dim=matrix.shape[1]),
        multi_task=True,
        device=CPU,
    )
    assert model.embedding.weight.requires_grad


# --------------------------------------------------------- unsupported flags

@pytest.mark.parametrize("flag", ["attention_heads", "pretrained_embeddings"])
def test_ffnn_rejects_options_it_cannot_honour(flag):
    """
    The FFNN reads a fixed 300-dim spaCy vector, so it has no embedding layer
    and no attention over time. Asking for either must fail rather than be
    quietly ignored.
    """
    value = 4 if flag == "attention_heads" else True
    with pytest.raises(ValueError, match=flag):
        build_model("ffnn", {"dropout": 0.3, flag: value}, multi_task=False, device=CPU)


# ----------------------------------------------------------- CLI plumbing

@pytest.mark.parametrize(
    "argv, expected",
    [
        (["--model_type", "gru", "--attention-heads", "4"], {"attention_heads": 4}),
        (["--model_type", "gru", "--pretrained-embeddings"], {"pretrained_embeddings": True}),
        (["--model_type", "gru", "--hidden-dim", "256", "--embedding-dim", "200"],
         {"hidden_dim": 256, "embedding_dim": 200}),
        (["--model_type", "gru", "--focal-gamma", "2.0"], {"focal_gamma": 2.0}),
        (["--model_type", "gru", "--lr-schedule"], {"lr_schedule": True}),
        (["--model_type", "gru", "--lr-schedule", "--lr-schedule-patience", "0"],
         {"lr_schedule": True, "lr_schedule_patience": 0}),
        (["--model_type", "gru", "--oversample"], {"oversample": True}),
        (["--model_type", "gru", "--no-class-weights"], {"class_weights": False}),
        (["--model_type", "gru", "--dropout", "0.45"], {"dropout": 0.45}),
        (["--model_type", "gru", "--w-dept", "0.8"], {"w_dept": 0.8}),
    ],
)
def test_command_line_flags_become_config_overrides(argv, expected, monkeypatch):
    """
    Every experiment in the batch scripts is expressed as a CLI flag, so the
    flag-to-config step is checked here without training anything.
    """
    from server.nlp.training import train as train_module

    captured = {}

    def fake_train_model(**kwargs):
        captured.update(kwargs)
        return 0.0

    monkeypatch.setattr(train_module, "train_model", fake_train_model)
    monkeypatch.setattr("sys.argv", ["train.py", *argv])
    train_module.main()

    overrides = captured["overrides"] or {}
    for key, value in expected.items():
        assert overrides.get(key) == value, f"--{key} did not reach the config"
