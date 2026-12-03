"""V1(e)/(g) plus the stage-2 compatibility acceptance: a one-epoch fit, EMA in
the checkpoint, ``load_from_checkpoint`` and the plain ``load_state_dict`` restore
path both reproduce the eval logits."""

import time

import pytest
import pytorch_lightning as pl
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

import ptx3.model.classifier as classifier_module
from ptx3.model.classifier import (
    PTXClassifier,
    _classification_metrics_at_threshold,
)
from ptx3.model.ema import EmaWeights
from ptx3.model.heads import InferenceNet


def _recipe(
    ema_enabled=True,
    mixstyle_enabled=True,
    loss="weighted_bce",
    bn_mode="train",
    wd_scope="all",
    horizon=20,
    update_every_steps=1,
    start_step=0,
):
    recipe = {
        "candidate_id": "D05",
        "order_rank": 5,
        "backbone": "densenet121",
        "timm_name": "densenet121",
        "photometric_enabled": False,
        "ema_enabled": bool(ema_enabled),
        "mixstyle_enabled": bool(mixstyle_enabled),
        "loss": loss,
        "deviations": [],
        "img_size": 64,
        "cv": {
            "k_folds": 2,
            "seed": 42,
            "max_epochs": 1,
            "patience": 5,
            "min_delta": 0.0,
            "target_sensitivity": 0.95,
        },
        "optim": {
            "name": "adamw",
            "lr": 1.0e-4,
            "betas": [0.9, 0.999],
            "eps": 1.0e-8,
            "weight_decay": 0.01,
            "weight_decay_scope": wd_scope,
        },
        "schedule": {
            "name": "cosine_epoch",
            "horizon_epochs": int(horizon),
            "warmup_epochs": 0,
            "min_lr_ratio": 0.0,
        },
        "train": {
            "batch_size": 4,
            "accumulate_grad_batches": 1,
            "precision": "32",
            "num_workers": 0,
            "deterministic": False,
            "bn_mode": bn_mode,
        },
        "input": {"normalization": "none"},
        "geometric_aug": "stage2",
        "photometric": {},
        "ema": {
            "decay": 0.9,
            "update_every_steps": int(update_every_steps),
            "start_step": int(start_step),
            "buffers": "ema",
            "eval_weights": "ema",
            "fd_decay_rule": "same",
        },
        "mixstyle": {
            "p": 1.0,
            "alpha": 0.1,
            "eps": 1.0e-6,
            "mix": "random",
            "layers": {"densenet121": ["features.denseblock1"]},
        },
        "head": {"type": "draelos", "conv_channels": 64, "conv_kernel": 2},
        "cost_rule": "train_flops",
    }
    return recipe


class _DictDataset(Dataset):
    def __init__(self, n=8):
        generator = torch.Generator().manual_seed(0)
        self.x = torch.rand(n, 1, 64, 64, generator=generator)
        self.y = torch.tensor([index % 2 for index in range(n)])

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        return {
            "data": self.x[index],
            "label": self.y[index],
            "pid": f"img-{index}",
        }


def _bn_modules(module):
    return [m for m in module.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]


def test_bn_mode_frozen_moves_backbone_bn_to_eval_but_keeps_training():
    frozen = PTXClassifier(_recipe(bn_mode="frozen"), 1.0, pretrained=False)
    frozen.train()
    assert frozen.training is True
    assert _bn_modules(frozen.net)
    assert all(not module.training for module in _bn_modules(frozen.net))
    assert frozen.net.backbone.features.denseblock1.training is True
    assert frozen.ema.module.training is False

    default = PTXClassifier(_recipe(), 1.0, pretrained=False)
    default.train()
    assert all(module.training for module in _bn_modules(default.net))


def test_unknown_bn_mode_and_ema_cadence_are_rejected():
    with pytest.raises(ValueError):
        PTXClassifier(_recipe(bn_mode="half_frozen"), 1.0, pretrained=False)
    with pytest.raises(ValueError):
        PTXClassifier(_recipe(update_every_steps=0), 1.0, pretrained=False)


def test_ema_copy_has_no_mixstyle_hooks_and_enters_the_state_dict():
    clf = PTXClassifier(_recipe(), 1.0, pretrained=False)
    assert isinstance(clf.ema, EmaWeights)
    net_hooks = sum(len(module._forward_hooks) for module in clf.net.modules())
    ema_hooks = sum(len(module._forward_hooks) for module in clf.ema.module.modules())
    assert net_hooks == 1
    assert ema_hooks == 0

    keys = set(clf.state_dict())
    assert "net.backbone.features.conv0.weight" in keys
    assert "ema.module.backbone.features.conv0.weight" in keys
    assert "ema.n_averaged" in keys
    assert "pos_weight" in keys


def test_loss_and_effective_pos_weight():
    unweighted = PTXClassifier(_recipe(loss="unweighted_bce"), 4.0, pretrained=False)
    assert unweighted.effective_pos_weight == 1.0
    assert float(unweighted.pos_weight) == 1.0

    weighted = PTXClassifier(_recipe(), 3.5, pretrained=False)
    assert weighted.effective_pos_weight == 3.5
    assert float(weighted.pos_weight) == 3.5


def test_optimizer_groups_scheduler_interval_and_horizon_override():
    clf = PTXClassifier(_recipe(), 1.0, pretrained=False)
    configured = clf.configure_optimizers()
    optimizer = configured["optimizer"]
    scheduler = configured["lr_scheduler"]["scheduler"]
    assert configured["lr_scheduler"]["interval"] == "epoch"
    assert len(optimizer.param_groups) == 1
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1.0e-4)
    assert optimizer.param_groups[0]["weight_decay"] == pytest.approx(0.01)

    # horizon override: f(1) of a 2-epoch cosine is 0.5, not the 20-epoch 0.994.
    short = PTXClassifier(
        _recipe(horizon=20), 1.0, pretrained=False, schedule_horizon=2
    )
    assert short.schedule_horizon == 2
    configured = short.configure_optimizers()
    optimizer = configured["optimizer"]
    scheduler = configured["lr_scheduler"]["scheduler"]
    optimizer.step()
    scheduler.step()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1.0e-4 * 0.5)


def test_weight_decay_scope_no_bias_norm():
    clf = PTXClassifier(_recipe(wd_scope="no_bias_norm"), 1.0, pretrained=False)
    groups = clf.configure_optimizers()["optimizer"].param_groups
    assert len(groups) == 2
    assert {round(float(group["weight_decay"]), 2) for group in groups} == {0.0, 0.01}
    decayed = {id(param) for param in groups[0]["params"]}
    undecayed = {id(param) for param in groups[1]["params"]}
    assert decayed and undecayed
    for name, param in clf.net.named_parameters():
        parent = clf.net.get_submodule(name.rsplit(".", 1)[0])
        if name.endswith("bias") or isinstance(parent, nn.modules.batchnorm._BatchNorm):
            assert id(param) in undecayed
        else:
            assert id(param) in decayed
    assert len(decayed) + len(undecayed) == sum(1 for _ in clf.net.parameters())


def test_end_to_end_fit_checkpoint_and_stage2_restore_path(tmp_path):
    torch.manual_seed(0)
    dataset = _DictDataset()
    train_loader = DataLoader(dataset, batch_size=4, shuffle=False)
    val_loader = DataLoader(dataset, batch_size=8, shuffle=False)

    sink = []
    clf = PTXClassifier(_recipe(), pos_weight=1.0, pretrained=False, cost_sink=sink)
    trainer = pl.Trainer(
        max_epochs=1,
        accelerator="cpu",
        devices=1,
        limit_train_batches=2,
        limit_val_batches=1,
        num_sanity_val_steps=0,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
    )
    trainer.fit(clf, train_loader, val_loader)

    assert "val/loss" in trainer.callback_metrics
    assert "val/auc" in trainer.callback_metrics
    assert len(sink) == 1
    assert sink[0]["optimizer_steps"] == 2
    assert sink[0]["n_trainable_params"] > 0
    assert sink[0]["ema_updates"] == 2
    assert sink[0]["train_seconds"] >= 0.0
    assert sink[0]["peak_memory_bytes"] is None  # CPU run
    assert clf.ema.n_updates == 2

    clf.eval()
    generator = torch.Generator().manual_seed(7)
    x_eval = torch.rand(3, 1, 64, 64, generator=generator)
    with torch.no_grad():
        reference = clf(x_eval)
        raw = clf.net(x_eval)
        ema_direct = clf.ema.module(x_eval)
    assert torch.equal(reference, ema_direct)
    assert not torch.allclose(reference, raw)

    checkpoint = str(tmp_path / "final.ckpt")
    trainer.save_checkpoint(checkpoint)
    loaded = PTXClassifier.load_from_checkpoint(
        checkpoint, pretrained=False, map_location="cpu"
    )
    loaded.eval()
    with torch.no_grad():
        reloaded = loaded(x_eval)
    assert torch.equal(reloaded, reference)

    fresh = PTXClassifier(_recipe(), pos_weight=1.0, pretrained=False)
    result = fresh.load_state_dict(clf.state_dict())
    assert not result.missing_keys
    assert not result.unexpected_keys
    fresh.eval()
    with torch.no_grad():
        restored = fresh(x_eval)
    assert torch.equal(restored, reference)

    exported = clf.export_inference_net()
    assert isinstance(exported, InferenceNet)
    assert exported.training is False
    assert all(len(module._forward_hooks) == 0 for module in exported.modules())
    with torch.no_grad():
        exported_logits = exported(x_eval)
    assert torch.equal(exported_logits, reference)
    # The EMA export must carry gradients for gradient-based XAI (HiResCAM identity).
    from ptx3.xai.cams import hirescam_identity

    assert hirescam_identity(exported, x_eval[:1], rtol=1e-4).ok


def test_export_without_ema_uses_the_raw_network():
    clf = PTXClassifier(_recipe(ema_enabled=False), 1.0, pretrained=False)
    assert clf.ema is None
    clf.eval()
    x = torch.rand(2, 1, 64, 64, generator=torch.Generator().manual_seed(3))
    exported = clf.export_inference_net()
    assert all(len(module._forward_hooks) == 0 for module in exported.modules())
    with torch.no_grad():
        assert torch.equal(exported(x), clf.net(x))


def test_ema_update_cadence_honours_update_every_and_start_step():
    torch.manual_seed(0)
    dataset = _DictDataset(n=12)
    loader = DataLoader(dataset, batch_size=4, shuffle=False)
    recipe = _recipe(update_every_steps=2, start_step=2)
    clf = PTXClassifier(recipe, pos_weight=1.0, pretrained=False)
    trainer = pl.Trainer(
        max_epochs=1,
        accelerator="cpu",
        devices=1,
        limit_train_batches=3,
        limit_val_batches=0,
        num_sanity_val_steps=0,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
    )
    trainer.fit(clf, loader)
    # steps 1, 2, 3: only step 2 satisfies both cadence conditions.
    assert trainer.global_step == 3
    assert clf.ema.n_updates == 1


def _fit(clf, n, batch_size, accumulate=1):
    loader = DataLoader(_DictDataset(n=n), batch_size=batch_size, shuffle=False)
    trainer = pl.Trainer(
        max_epochs=1,
        accelerator="cpu",
        devices=1,
        limit_val_batches=0,
        num_sanity_val_steps=0,
        accumulate_grad_batches=accumulate,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
    )
    trainer.fit(clf, loader)
    return trainer


def test_ema_updates_once_per_optimizer_step_under_accumulation():
    torch.manual_seed(0)
    clf = PTXClassifier(_recipe(), pos_weight=1.0, pretrained=False)
    trainer = _fit(clf, n=16, batch_size=4, accumulate=2)
    assert trainer.global_step == 2
    assert clf.ema.n_updates == 2


def test_recompute_buffers_are_applied_at_train_end_without_validation():
    torch.manual_seed(0)
    recipe = _recipe(mixstyle_enabled=False)
    recipe["ema"]["buffers"] = "recompute"
    clf = PTXClassifier(recipe, pos_weight=1.0, pretrained=False)
    bn_name = next(
        name
        for name, module in clf.ema.module.named_modules()
        if isinstance(module, nn.modules.batchnorm._BatchNorm)
    )
    _fit(clf, n=8, batch_size=4)
    ema_stats = clf.ema.module.get_submodule(bn_name).running_mean
    raw_stats = clf.net.get_submodule(bn_name).running_mean
    # Without recompute, AveragedModel(use_buffers=False) keeps the EMA buffers equal
    # to the raw network's; recompute re-estimates them under the EMA weights.
    assert not torch.allclose(ema_stats, raw_stats)


class _RngDrawEval(Dataset):
    """Eval split whose (discarded) transform draws from the global torch RNG.

    A real deterministic eval transform does not draw, so a guard that only works
    because nothing consumes the RNG would be untested; this wrapper forces the
    train-eval pass to advance the global state unless it is saved and restored.
    """

    def __init__(self, source):
        self.source = source

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        torch.rand(1)
        return self.source[index]


def _zeroed_classifier(
    recipe, eval_dataset=None, eval_indices=None, sink=None
):
    clf = PTXClassifier(
        recipe,
        pos_weight=1.0,
        pretrained=False,
        train_eval_dataset=eval_dataset,
        train_eval_indices=eval_indices,
        train_log_sink=sink,
    )
    with torch.no_grad():
        for parameter in clf.net.parameters():
            parameter.zero_()
    return clf


def _log_trainer(max_epochs):
    return pl.Trainer(
        max_epochs=max_epochs,
        accelerator="cpu",
        devices=1,
        limit_val_batches=0,
        num_sanity_val_steps=0,
        deterministic=True,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
    )


def test_train_log_metrics_helper_matches_hand_computed_cells():
    # scores: pos 0.9, neg 0.9, pos 0.2, neg 0.1 at tau 0.5 -> tp 1, fp 1, fn 1, tn 1
    metrics = _classification_metrics_at_threshold(
        [1, 0, 1, 0], [0.9, 0.9, 0.2, 0.1], 0.5
    )
    assert metrics["tp"] == 1 and metrics["fp"] == 1
    assert metrics["fn"] == 1 and metrics["tn"] == 1
    assert metrics["sensitivity"] == pytest.approx(0.5)
    assert metrics["specificity"] == pytest.approx(0.5)
    assert metrics["ppv"] == pytest.approx(0.5)
    assert metrics["npv"] == pytest.approx(0.5)
    assert metrics["acc"] == pytest.approx(0.5)
    assert metrics["f1"] == pytest.approx(0.5)
    assert metrics["mcc"] == pytest.approx(0.0)
    assert metrics["balanced_acc"] == pytest.approx(0.5)
    # 1/2 two-sided exact Clopper-Pearson at 95%
    assert metrics["sensitivity_ci"] == pytest.approx(
        [0.01257911709342505, 0.9874208829065749]
    )
    assert metrics["specificity_ci"] == pytest.approx(
        [0.01257911709342505, 0.9874208829065749]
    )
    # four positive/negative pairs: tie 0.5, win, loss, win -> 2.5/4
    assert metrics["auc"] == pytest.approx(0.625)
    # AP: at the tied top score precision is 1/2, then recall 1 at precision 2/3
    assert metrics["auprc"] == pytest.approx(0.5 * 0.5 + 0.5 * (2.0 / 3.0))
    assert metrics["brier"] == pytest.approx(0.3675)
    assert metrics["brier_reference"] == pytest.approx(0.25)
    assert metrics["acc_always_negative"] == pytest.approx(0.5)
    assert metrics["prevalence"] == pytest.approx(0.5)
    assert metrics["n"] == 4 and metrics["n_pos"] == 2 and metrics["n_neg"] == 2
    assert metrics["tau"] == 0.5

    # the decision is inclusive: prob == tau is positive
    included = _classification_metrics_at_threshold([1, 0], [0.5, 0.499999], 0.5)
    assert included["tp"] == 1 and included["fp"] == 0

    # undefined cells are None, never 0 or NaN
    single_class = _classification_metrics_at_threshold([0, 0], [0.1, 0.2], 0.5)
    assert single_class["auc"] is None and single_class["auprc"] is None
    assert single_class["sensitivity"] is None
    assert single_class["specificity"] == pytest.approx(1.0)
    assert single_class["f1"] is None and single_class["mcc"] is None
    assert single_class["acc_always_negative"] == pytest.approx(1.0)

    empty = _classification_metrics_at_threshold([], [], 0.5)
    assert empty["n"] == 0 and empty["auc"] is None and empty["ppv"] is None


def test_train_log_series_has_one_entry_per_epoch_with_constant_model():
    recipe = _recipe(ema_enabled=False, mixstyle_enabled=False)
    recipe["optim"]["lr"] = 0.0  # keep every epoch at the same zero logits
    recipe["train_log"] = {"threshold": 0.5, "every_n_epochs": 1}
    dataset = _DictDataset(n=8)  # four positives, four negatives
    sink = []
    clf = _zeroed_classifier(recipe, eval_dataset=dataset, sink=sink)
    loader = DataLoader(dataset, batch_size=4, shuffle=False)
    _log_trainer(max_epochs=2).fit(clf, loader)

    assert [entry["epoch"] for entry in sink] == [1, 2]
    for entry in sink:
        # zero logits -> every probability is exactly 0.5; p >= 0.5 predicts all
        # positive, so tp=4 fp=4 fn=0 tn=0
        assert entry["tp"] == 4 and entry["fp"] == 4
        assert entry["fn"] == 0 and entry["tn"] == 0
        assert entry["tau"] == 0.5
        assert entry["n"] == 8 and entry["n_pos"] == 4 and entry["n_neg"] == 4
        assert entry["sensitivity"] == pytest.approx(1.0)
        assert entry["sensitivity_ci"] == pytest.approx([0.3976353643835253, 1.0])
        assert entry["specificity"] == pytest.approx(0.0)
        assert entry["specificity_ci"] == pytest.approx(
            [0.0, 0.6023646356164747]
        )
        assert entry["ppv"] == pytest.approx(0.5)
        assert entry["npv"] is None  # tn + fn == 0
        assert entry["acc"] == pytest.approx(0.5)
        assert entry["f1"] == pytest.approx(2.0 / 3.0)
        assert entry["mcc"] is None  # a zero confusion-matrix factor
        assert entry["balanced_acc"] == pytest.approx(0.5)
        assert entry["auc"] == pytest.approx(0.5)
        assert entry["auprc"] == pytest.approx(0.5)
        assert entry["brier"] == pytest.approx(0.25)
        assert entry["brier_reference"] == pytest.approx(0.25)


def test_train_log_uses_the_eval_dataset_and_every_n_epochs():
    recipe = _recipe(ema_enabled=False, mixstyle_enabled=False)
    recipe["optim"]["lr"] = 0.0
    recipe["train_log"] = {"threshold": 0.5, "every_n_epochs": 2}

    class _AllNegative(Dataset):
        def __init__(self, source):
            self.x = source.x

        def __len__(self):
            return len(self.x)

        def __getitem__(self, index):
            return {
                "data": self.x[index],
                "label": torch.tensor(0, dtype=torch.long),
                "pid": "neg-{}".format(index),
            }

    train_dataset = _DictDataset(n=8)  # training labels would give four positives
    eval_dataset = _AllNegative(train_dataset)
    sink = []
    clf = _zeroed_classifier(recipe, eval_dataset=eval_dataset, sink=sink)
    loader = DataLoader(train_dataset, batch_size=4, shuffle=False)
    _log_trainer(max_epochs=3).fit(clf, loader)

    assert [entry["epoch"] for entry in sink] == [2]
    entry = sink[0]
    # The block was scored on the eval split, not on the augmented train split.
    assert entry["n_pos"] == 0 and entry["n_neg"] == 8
    assert entry["auc"] is None and entry["auprc"] is None
    assert entry["sensitivity"] is None
    assert entry["specificity"] == pytest.approx(0.0)
    assert entry["ppv"] == pytest.approx(0.0)


def _fit_for_trajectory(seed, with_train_log):
    torch.manual_seed(0)
    recipe = _recipe(mixstyle_enabled=False)
    recipe["train_log"] = {"threshold": 0.5, "every_n_epochs": 1}
    dataset = _DictDataset(n=8)
    sink = [] if with_train_log else None
    clf = PTXClassifier(
        recipe,
        pos_weight=1.0,
        pretrained=False,
        train_eval_dataset=_RngDrawEval(dataset) if with_train_log else None,
        train_log_sink=sink,
    )
    pl.seed_everything(seed, workers=True)
    train_loader = DataLoader(dataset, batch_size=4, shuffle=True)
    val_loader = DataLoader(dataset, batch_size=8, shuffle=False)
    trainer = pl.Trainer(
        max_epochs=2,
        accelerator="cpu",
        devices=1,
        deterministic=True,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        num_sanity_val_steps=0,
    )
    trainer.fit(clf, train_loader, val_loader)
    weights = {name: value.detach().clone() for name, value in clf.state_dict().items()}
    return weights, float(trainer.callback_metrics["val/auc"]), sink


def test_train_log_pass_does_not_change_the_training_trajectory():
    without_weights, without_auc, _ = _fit_for_trajectory(123, False)
    with_weights, with_auc, sink = _fit_for_trajectory(123, True)

    assert sink and len(sink) == 2
    assert with_auc == pytest.approx(without_auc)
    assert set(with_weights) == set(without_weights)
    for name, value in without_weights.items():
        assert torch.equal(with_weights[name], value), name


def test_train_eval_pass_restores_the_global_rng():
    recipe = _recipe(ema_enabled=False, mixstyle_enabled=False)
    dataset = _DictDataset(n=4)
    eval_dataset = _RngDrawEval(dataset)
    clf = _zeroed_classifier(
        recipe,
        eval_dataset=eval_dataset,
        eval_indices=list(range(len(dataset))),
    )
    state = torch.get_rng_state().clone()
    clf.evaluate_train([0.5])
    assert torch.equal(torch.get_rng_state(), state)

    # Prove the wrapper really advances the RNG when it is played without the guard.
    state = torch.get_rng_state().clone()
    for index in range(len(eval_dataset)):
        eval_dataset[index]
    assert not torch.equal(torch.get_rng_state(), state)


def test_train_log_records_non_finite_probabilities_without_raising():
    import numpy as np

    recipe = _recipe(ema_enabled=False, mixstyle_enabled=False)
    clf = _zeroed_classifier(recipe, eval_dataset=_DictDataset(n=4))
    clf._collect_train_predictions = lambda indices=None, require_ids=True: (
        np.array(["img-0", "img-1", "img-2", "img-3"]),
        np.array([1, 0, 1, 0]),
        np.array([np.nan, 0.2, 0.3, 0.4]),
    )
    block = clf.evaluate_train([0.5])[0]
    assert block["non_finite_probs"] == 1
    assert block["n"] == 4 and block["n_pos"] == 2 and block["n_neg"] == 2
    assert block["auc"] is None and block["ppv"] is None and block["brier"] is None
    assert block["tau"] == 0.5


def test_evaluate_train_times_the_metric_computation(monkeypatch):
    recipe = _recipe(ema_enabled=False, mixstyle_enabled=False)
    dataset = _DictDataset(n=4)
    clf = _zeroed_classifier(
        recipe,
        eval_dataset=dataset,
        eval_indices=list(range(len(dataset))),
    )
    original = classifier_module._classification_metrics_at_threshold

    def slow_metrics(labels, probs, threshold):
        time.sleep(0.05)
        return original(labels, probs, threshold)

    monkeypatch.setattr(
        classifier_module, "_classification_metrics_at_threshold", slow_metrics
    )
    clf._train_eval_seconds = 0.0
    clf.evaluate_train([0.5, 0.6])
    # One timer must span the whole diagnostic operation: the forward pass plus the
    # metric computation (two 0.05 s calls). Timing only the data pass would leave this
    # near zero, which is exactly what `train_seconds` must not include.
    assert clf._train_eval_seconds >= 0.09


def test_diagnose_train_returns_per_image_rows_on_the_eval_indices():
    recipe = _recipe(ema_enabled=False, mixstyle_enabled=False)
    recipe["optim"]["lr"] = 0.0
    dataset = _DictDataset(n=8)
    indices = [0, 2, 4, 6]
    clf = _zeroed_classifier(
        recipe, eval_dataset=dataset, eval_indices=indices
    )

    blocks, rows = clf.diagnose_train(
        [0.5], fold=3, checkpoint="checkpoints/fold_3/best-1.ckpt"
    )

    assert len(blocks) == 1 and blocks[0]["n"] == 4
    assert [row["image_id"] for row in rows] == [
        "img-0", "img-2", "img-4", "img-6"
    ]
    for row in rows:
        assert row["label"] == int(dataset.y[int(row["image_id"].split("-")[1])])
        assert row["prob"] == pytest.approx(0.5)
        assert row["fold"] == 3
        assert row["checkpoint"] == "checkpoints/fold_3/best-1.ckpt"
    # The per-image rows reproduce the aggregate block.
    assert blocks[0]["tp"] == sum(
        1 for row in rows if row["label"] == 1 and row["prob"] >= 0.5
    )
    assert blocks[0]["n_pos"] == sum(1 for row in rows if row["label"] == 1)


def test_train_diagnostic_refuses_to_key_a_row_without_an_image_id():
    recipe = _recipe(ema_enabled=False, mixstyle_enabled=False)

    class _NoId(Dataset):
        def __len__(self):
            return 2

        def __getitem__(self, index):
            return {
                "data": torch.zeros(1, 64, 64),
                "label": torch.tensor(index),
            }

    clf = _zeroed_classifier(
        recipe, eval_dataset=_NoId(), eval_indices=[0, 1]
    )
    with pytest.raises(RuntimeError, match="cannot be keyed"):
        clf.diagnose_train([0.5])


def test_train_log_epoch_path_does_not_require_image_ids():
    recipe = _recipe(ema_enabled=False, mixstyle_enabled=False)
    recipe["optim"]["lr"] = 0.0
    recipe["train_log"] = {"threshold": 0.5, "every_n_epochs": 1}

    class _NoId(Dataset):
        def __len__(self):
            return 4

        def __getitem__(self, index):
            return {
                "data": torch.zeros(1, 64, 64),
                "label": torch.tensor(index % 2),
            }

    sink = []
    clf = _zeroed_classifier(
        recipe, eval_dataset=_NoId(), sink=sink
    )
    loader = DataLoader(_NoId(), batch_size=2, shuffle=False)
    _log_trainer(max_epochs=1).fit(clf, loader)

    # The per-epoch curve is diagnostic-only and must never abort on a dataset that
    # has no per-image ID; only the per-image `diagnose_train` path requires one.
    assert len(sink) == 1
    assert sink[0]["n"] == 4 and sink[0]["tau"] == 0.5
