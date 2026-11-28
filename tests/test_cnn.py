"""Test cho methods/cnn.py: phần thuần (EarlyStopper, pos_weight). Không cần torch, chạy ở mọi nơi."""
import pandas as pd
import pytest

from glasses.methods.cnn import CnnMethod, EarlyStopper, pos_weight_from_labels


def feed(stopper, losses, aucs):
    flags = [stopper.update(e, l, a) for e, (l, a) in enumerate(zip(losses, aucs), start=1)]
    return flags


def test_val_loss_rule_picks_lowest_loss_and_stops_after_patience():
    s = EarlyStopper("val_loss", patience=3)
    flags = feed(s, [0.5, 0.4, 0.45, 0.46, 0.47, 0.48], [0.9] * 6)
    assert s.best_epoch == 2 and flags[:2] == [True, True] and not any(flags[2:])
    assert s.bad_epochs == 4 and s.should_stop


def test_val_loss_rule_still_separates_epochs_when_auc_is_saturated():
    s = EarlyStopper("val_loss", patience=10)
    feed(s, [0.30, 0.10, 0.02, 0.05], [1.0, 1.0, 1.0, 1.0])
    assert s.best_epoch == 3                              # AUC hoà ở 1.0 nhưng log-loss vẫn chỉ ra epoch 3


def test_val_auc_rule_keeps_the_earliest_epoch_on_ties():
    s = EarlyStopper("val_auc", patience=2)
    feed(s, [0.3, 0.2, 0.1], [1.0, 1.0, 1.0])
    assert s.best_epoch == 1 and s.should_stop            # giống notebook 2: không có cải thiện thật thì giữ epoch đầu


def test_early_stopper_does_not_stop_while_improving():
    s = EarlyStopper("val_loss", patience=2)
    feed(s, [0.5, 0.4, 0.3, 0.2], [0.9] * 4)
    assert not s.should_stop and s.best_epoch == 4


def test_early_stopper_rejects_unknown_rule():
    with pytest.raises(ValueError, match="val_loss"):
        EarlyStopper("accuracy")


def test_pos_weight_is_negatives_over_positives():
    assert pos_weight_from_labels([0] * 60 + [1] * 40) == pytest.approx(1.5)


def test_pos_weight_needs_both_classes():
    with pytest.raises(ValueError, match="hai lớp"):
        pos_weight_from_labels([0, 0, 0])
    with pytest.raises(ValueError, match="hai lớp"):
        pos_weight_from_labels([1, 1])


def test_predict_before_fit_fails():
    with pytest.raises(RuntimeError, match="chưa fit"):
        CnnMethod("/data").predict_score(pd.DataFrame({"name": [], "split": [], "label": []}), "roi")