"""
Tests for the smallest-class handling (gap 4).

The eight departments are ~19:1 imbalanced: Debt Collection has 38,329 training
rows, Money Transfers & Digital Services 1,991. Two levers exist - class
weights in the loss and inverse-frequency oversampling in the DataLoader - and
they correct the same imbalance, so applying both can overshoot. These tests
check the sampler really balances what the model sees, and that each lever can
be switched off so the two can be measured apart rather than assumed to
combine.
"""

import os

import pytest

torch = pytest.importorskip("torch")

from server.nlp.labels import taxonomy

TRAIN_CSV = os.path.join("datasets", "train", "complaints_train.csv")
requires_splits = pytest.mark.skipif(
    not os.path.exists(TRAIN_CSV),
    reason="No train split - run server.nlp.training.prepare_data first.",
)


class FakeDataset:
    """Only `.df["department"]` is needed, so the real 160k-row CSV is not."""

    def __init__(self, departments):
        import pandas as pd
        self.df = pd.DataFrame({"department": departments})


def test_sampler_weights_are_inversely_proportional_to_class_size():
    from server.nlp.training.train import build_sampler

    common, rare = taxonomy.DEPARTMENTS[0], taxonomy.DEPARTMENTS[1]
    departments = [common] * 90 + [rare] * 10
    sampler = build_sampler(FakeDataset(departments))

    weights = torch.as_tensor(list(sampler.weights), dtype=torch.double)
    # A class 9x rarer must be 9x more likely to be drawn per row.
    assert torch.isclose(weights[-1] / weights[0], torch.tensor(9.0, dtype=torch.double))


def test_sampler_draws_the_rare_class_far_more_often_than_its_share():
    from server.nlp.training.train import build_sampler

    common, rare = taxonomy.DEPARTMENTS[0], taxonomy.DEPARTMENTS[1]
    departments = [common] * 950 + [rare] * 50      # rare class is 5% of rows
    sampler = build_sampler(FakeDataset(departments))

    torch.manual_seed(0)
    drawn = list(sampler)
    rare_share = sum(1 for i in drawn if departments[i] == rare) / len(drawn)
    # Balanced sampling targets 50%; allow sampling noise but require it to be
    # nowhere near the natural 5%.
    assert 0.40 < rare_share < 0.60, rare_share


def test_sampler_draws_the_same_number_of_rows_as_the_dataset():
    """An epoch must stay the same length, or timings stop being comparable."""
    from server.nlp.training.train import build_sampler

    departments = [taxonomy.DEPARTMENTS[0]] * 80 + [taxonomy.DEPARTMENTS[1]] * 20
    sampler = build_sampler(FakeDataset(departments))
    assert sampler.num_samples == 100
    assert len(list(sampler)) == 100


def test_sampler_replaces_so_rare_rows_can_repeat():
    from server.nlp.training.train import build_sampler

    sampler = build_sampler(FakeDataset([taxonomy.DEPARTMENTS[0]] * 99 + [taxonomy.DEPARTMENTS[1]]))
    assert sampler.replacement is True


def test_class_weights_can_be_switched_off():
    """`--no-class-weights` must reach the loss, not be silently ignored."""
    from server.nlp.training.losses import MultiTaskLoss

    unweighted = MultiTaskLoss(department_class_weights=None, urgency_class_weights=None)
    assert unweighted.department_loss.weight is None

    weights = torch.ones(len(taxonomy.DEPARTMENTS))
    weighted = MultiTaskLoss(department_class_weights=weights,
                             urgency_class_weights=torch.ones(len(taxonomy.URGENCY_LEVELS)))
    assert weighted.department_loss.weight is not None


def test_loss_weights_can_be_overridden_per_run():
    """The hyperparameter search varies w_dept, so it must be settable."""
    from server.nlp.training.losses import MultiTaskLoss

    loss = MultiTaskLoss(w_dept=0.8, w_urgency=0.2)
    assert loss.w_dept == 0.8
    assert loss.w_urgency == 0.2


@requires_splits
def test_the_real_train_split_is_imbalanced_as_documented():
    """Guards the premise: if the imbalance vanished, gap 4 would be moot."""
    import pandas as pd

    counts = pd.read_csv(TRAIN_CSV, usecols=["department"])["department"].value_counts()
    assert counts.max() / counts.min() > 10, counts.to_dict()
    assert counts.idxmin() == "Money Transfers & Digital Services"


@requires_splits
def test_oversampling_balances_the_real_train_split():
    from server.nlp.training.train import build_dataloaders

    train_loader, _ = build_dataloaders("gru", batch_size=256, dynamic_padding=True, oversample=True)

    torch.manual_seed(0)
    seen = torch.zeros(len(taxonomy.DEPARTMENTS))
    for index, batch in enumerate(train_loader):
        seen += torch.bincount(batch[2], minlength=len(taxonomy.DEPARTMENTS))
        if index >= 7:
            break

    share = seen / seen.sum()
    expected = 1.0 / len(taxonomy.DEPARTMENTS)
    assert share.min() > expected * 0.7, share.tolist()
    assert share.max() < expected * 1.3, share.tolist()
