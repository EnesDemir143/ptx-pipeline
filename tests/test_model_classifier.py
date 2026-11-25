"""V1(e)/(g) plus the stage-2 compatibility acceptance: a one-epoch fit, EMA in
the checkpoint, ``load_from_checkpoint`` and the plain ``load_state_dict`` restore
path both reproduce the eval logits."""

import pytest
import pytorch_lightning as pl
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ptx3.model.classifier import PTXClassifier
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
        "cost_rule": "optimizer_steps_x_params",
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
