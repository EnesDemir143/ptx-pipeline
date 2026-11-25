"""Development data and the locked evaluation cohorts (protokol §4.4, §4.7).

`dev_datasets` rebuilds stage 2's SIIM development split and proves the id set is the
frozen fold manifest's. `build_cohort` mirrors the cohort construction of stage 2's
`evaluate_kfold.fetch_results_per_resolution` with the same dataset classes, the same
frozen manifests and the same verification calls, but stops before inference: it
returns the dataset plus the id/label/source order the prediction writer needs, so a
cohort can never be scored from a re-built or re-ordered list. Nothing here catches a
missing manifest or file: stage 2's own error is the contract.
"""

from __future__ import annotations

import glob
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from torch.utils.data import ConcatDataset

from sharpness_matters.config.load_config import cfg
from sharpness_matters.ptx.corrected.eval_manifests import (
    load_e5_manifest,
    verify_dataset_against_frozen,
)
from sharpness_matters.ptx.corrected.frozen import (
    load_frozen,
    manifest_dir,
    sha256_file,
)
from sharpness_matters.ptx.corrected.make_chexlocalize import (
    CLS_MANIFEST_NAME as CHEXLOCALIZE_CLS_MANIFEST,
)
from sharpness_matters.ptx.corrected.make_fold_manifest import (
    FOLD_MANIFEST_NAME,
    load_fold_manifest,
)
from sharpness_matters.ptx.corrected.make_siim_holdout import (
    HOLDOUT_MANIFEST_NAME,
    load_and_verify_holdout,
)
from sharpness_matters.ptx.corrected.make_vindr_test import (
    MANIFEST_NAME as VINDR_TEST_MANIFEST,
    WIDE_COLUMNS as VINDR_WIDE_COLUMNS,
    WIDE_MANIFEST_NAME as VINDR_WIDE_MANIFEST,
    WIDE_SPLITS,
)
from sharpness_matters.ptx.datasets.chexlocalize_dataset import CheXlocalizeDataset
from sharpness_matters.ptx.datasets.ptx498_dataset import OODTestDataset
from sharpness_matters.ptx.datasets.siim_acr_classification_dataset import (
    ChestXrayDataset,
)
from sharpness_matters.ptx.datasets.vin_dataset import VinDataset

from .transforms import build_eval_transform, build_train_transform

# Locked evaluation rows (§6.4 / §6.5); the E5 variants are separate runs.
COHORTS: Tuple[str, ...] = (
    "holdout",
    "vindr_test",
    "vindr_wide",
    "chexlocalize",
    "ptx498",
    "ood_reference_like",
    "ood_clean",
)


@dataclass
class Cohort:
    """One locked evaluation cohort in dataset order.

    ``extra_columns`` keeps stage 2's exact prediction-CSV insert positions
    (``(None, name, values)`` appends); ``label_columns`` names every label column
    the cohort carries (`label`, and `label_any` for E2-wide).
    """

    dataset: Any
    ids: List[str]
    labels: np.ndarray
    sources: List[str]
    extra_columns: List[Tuple[Optional[int], str, list]]
    label_columns: List[str]


def _recipe_dict(recipe: Union[Dict[str, Any], Any]) -> Dict[str, Any]:
    if hasattr(recipe, "to_dict"):
        return recipe.to_dict()
    return recipe


def _img_size(recipe: Dict[str, Any]) -> int:
    return int(recipe["img_size"])


def _siim_dev_files() -> Tuple[List[str], str]:
    """Author development DICOM list and label csv, or stage 2's error."""
    data_dir = str(cfg.ptx.siim_acr.root_dir)
    train_glob = os.path.join(data_dir, "dicom-images-train", "*", "*", "*.dcm")
    file_paths = sorted(glob.glob(train_glob))
    label_csv = os.path.join(data_dir, "train-rle.csv")
    if not file_paths or not os.path.exists(label_csv):
        raise RuntimeError(
            "SIIM development data is not available: "
            f"found {len(file_paths)} DICOM files and label csv exists="
            f"{os.path.exists(label_csv)} under {data_dir}. Place the data first."
        )
    return file_paths, label_csv


def dev_datasets(recipe: Union[Dict[str, Any], Any]) -> Tuple[Any, Any]:
    """SIIM development split with the train / eval transforms (same ids).

    Both datasets are built from the author's `split='train'` construction, and their
    id set must equal the frozen fold manifest's: training reads folding from
    `manifests/siim_folds.csv`, so a mismatch would mean fold membership and pixels
    disagree.
    """
    config = _recipe_dict(recipe)
    img_size = _img_size(config)
    file_paths, label_csv = _siim_dev_files()
    train_ds = ChestXrayDataset(
        file_paths,
        label_csv,
        img_size=img_size,
        split="train",
        transform=build_train_transform(config),
    )
    eval_ds = ChestXrayDataset(
        file_paths,
        label_csv,
        img_size=img_size,
        split="train",
        transform=build_eval_transform(config),
    )
    manifest = load_fold_manifest()
    manifest_ids = {str(value) for value in manifest["image_id"]}
    dataset_ids = set(train_ds.image_ids)
    missing = sorted(manifest_ids - dataset_ids)
    extra = sorted(dataset_ids - manifest_ids)
    if missing or extra:
        raise RuntimeError(
            "SIIM development ids differ from the frozen fold manifest "
            f"({len(missing)} manifest-only, {len(extra)} dataset-only; "
            f"e.g. {missing[:5] or extra[:5]})"
        )
    return train_ds, eval_ds


def build_cohort(
    name: str,
    recipe: Union[Dict[str, Any], Any],
    e5_manifest: Optional[Union[str, Path]] = None,
    record: Optional[Dict[str, Any]] = None,
) -> Cohort:
    """Build one locked cohort exactly as stage 2's evaluator does (no inference).

    ``e5_manifest`` is required for the two E5 modes (stage 2 refuses to guess the ID
    set); ``record`` is the CV record of the checkpoint being evaluated and is only
    used for the holdout, where stage 2 proves the cohort is the development split's
    complement. Without a record the frozen holdout manifest is hash-verified and its
    order/labels are still checked against the loader.
    """
    config = _recipe_dict(recipe)
    img_size = _img_size(config)
    transform = build_eval_transform(config)
    extra_columns: List[Tuple[Optional[int], str, list]] = []
    label_columns: List[str] = ["label"]

    if name == "holdout":
        # §4.1 / §6: internal holdout is the frozen ID+label cohort, the complement
        # of the development manifest the checkpoints were trained on.
        file_paths, label_csv = _siim_dev_files()
        holdout_csv = Path(manifest_dir()) / HOLDOUT_MANIFEST_NAME
        if record is not None:
            frozen_holdout = load_and_verify_holdout(
                record,
                label_csv,
                holdout_path=holdout_csv,
                development_manifest=Path(manifest_dir()) / FOLD_MANIFEST_NAME,
            )
        else:
            frozen_holdout = load_frozen(holdout_csv)
        dataset = ChestXrayDataset(
            file_paths,
            label_csv,
            img_size=img_size,
            split="test",
            transform=transform,
            manifest_csv=str(holdout_csv),
        )
        ids = [str(value) for value in dataset.image_ids]
        frozen_ids = [str(value) for value in frozen_holdout["image_id"]]
        if ids != frozen_ids:
            raise RuntimeError(
                "holdout loader order differs from the frozen manifest: "
                f"{len(ids)} dataset ids vs {len(frozen_ids)} manifest ids"
            )
        frozen_labels = {
            str(image_id): int(label)
            for image_id, label in zip(
                frozen_holdout["image_id"], frozen_holdout["label"]
            )
        }
        mismatched = [
            image_id
            for image_id in ids
            if frozen_labels[image_id] != int(dataset.labels[image_id])
        ]
        if mismatched:
            raise RuntimeError(
                "holdout loader labels differ from the frozen manifest for "
                f"{len(mismatched)} ids, e.g. {mismatched[:5]}"
            )
        labels = np.asarray([int(dataset.labels[i]) for i in ids], dtype=int)
        sources = ["siim_acr"] * len(ids)
    elif name in ("ood_reference_like", "ood_clean"):
        if not e5_manifest:
            raise ValueError(
                f"validation_mode={name} needs the E5 manifest path "
                "(reference-like and clean are different ID sets)"
            )
        e5_path, e5_frame = load_e5_manifest(name, e5_manifest, manifest_dir())
        vin_ds = VinDataset(
            manifest_csv=str(e5_path), img_size=img_size, transform=transform
        )
        verify_dataset_against_frozen(vin_ds, e5_frame, what=f"{name} VinDr cohort")
        ptx_ds = OODTestDataset(img_size=img_size, transform=transform)
        dataset = ConcatDataset([vin_ds, ptx_ds])
        ids = [str(value) for value in vin_ds.image_ids] + [
            str(value) for value in ptx_ds.image_ids
        ]
        sources = ["vindr"] * len(vin_ds.image_ids) + ["ptx498"] * len(
            ptx_ds.image_ids
        )
        labels = np.asarray(
            [int(vin_ds.labels[i]) for i in vin_ds.image_ids]
            + [1] * len(ptx_ds.image_ids),
            dtype=int,
        )
    elif name == "vindr_test":
        # §4.4 E2: official test split only; no PTX-498 images are mixed in.
        manifest_csv = Path(manifest_dir()) / VINDR_TEST_MANIFEST
        frozen_test = load_frozen(manifest_csv)
        dataset = VinDataset(
            manifest_csv=str(manifest_csv),
            root_dir=str(cfg.ptx.vindr.test_root_dir),
            img_size=img_size,
            transform=transform,
        )
        verify_dataset_against_frozen(dataset, frozen_test, what="VinDr test cohort")
        ids = [str(value) for value in dataset.image_ids]
        sources = ["vindr_test"] * len(ids)
        labels = np.asarray([int(dataset.labels[i]) for i in ids], dtype=int)
    elif name == "chexlocalize":
        # §4.4 E4: split and patient_id are kept so val/test/combined counts and
        # patient clustering stay visible.
        from sharpness_matters.ptx.evaluation.evaluate_kfold import (
            _chexlocalize_cohort_columns,
        )

        manifest_csv = Path(manifest_dir()) / CHEXLOCALIZE_CLS_MANIFEST
        frozen_cls = load_frozen(manifest_csv)
        dataset = CheXlocalizeDataset(
            str(manifest_csv), img_size, transform=transform
        )
        verify_dataset_against_frozen(
            dataset, frozen_cls, what="CheXlocalize classification cohort"
        )
        ids = [str(value) for value in dataset.image_ids]
        labels = np.asarray([int(dataset.labels[i]) for i in ids], dtype=int)
        cohort_columns = _chexlocalize_cohort_columns(
            manifest_csv, ids, manifest_frame=frozen_cls
        )
        extra_columns = [
            (None, "split", cohort_columns["split"]),
            (None, "patient_id", cohort_columns["patient_id"]),
        ]
        sources = [
            f"chexlocalize_{split}" for split in cohort_columns["split"]
        ]
    elif name == "vindr_wide":
        # §4.4 E2-wide: one frozen wide manifest carries both pre-registered labels;
        # the per-split views per root are temporary and never frozen themselves.
        manifest_csv = Path(manifest_dir()) / VINDR_WIDE_MANIFEST
        wide = load_frozen(manifest_csv)
        missing_wide = set(VINDR_WIDE_COLUMNS) - set(wide.columns)
        if missing_wide:
            raise KeyError(
                f"{manifest_csv} is missing columns {sorted(missing_wide)}; the "
                "frozen E2-wide manifest must carry both labels and split"
            )
        split_dir = Path(
            tempfile.mkdtemp(prefix=f"vindr_wide_{sha256_file(manifest_csv)[:12]}_")
        )
        split_datasets = []
        ids = []
        sources = []
        expected: List[int] = []
        split_values: List[str] = []
        label_any_values: List[int] = []
        for split in WIDE_SPLITS:
            part = wide.loc[wide["split"].astype(str) == split]
            if part.empty:
                raise RuntimeError(
                    f"Frozen {VINDR_WIDE_MANIFEST} has no {split} rows; the wide "
                    "cohort needs both splits"
                )
            split_csv = split_dir / f"{split}.csv"
            part[["image_id", "label"]].to_csv(split_csv, index=False)
            root = (
                cfg.ptx.vindr.root_dir
                if split == "train"
                else cfg.ptx.vindr.test_root_dir
            )
            split_ds = VinDataset(
                manifest_csv=str(split_csv),
                root_dir=str(root),
                img_size=img_size,
                transform=transform,
            )
            split_ids = [str(image_id) for image_id in split_ds.image_ids]
            if split_ids != part["image_id"].astype(str).tolist():
                raise RuntimeError(
                    f"{split}: VinDataset order differs from the frozen wide manifest"
                )
            frozen_split_labels = {
                str(image_id): int(label)
                for image_id, label in zip(part["image_id"], part["label"])
            }
            split_mismatched = [
                image_id
                for image_id in split_ids
                if int(split_ds.labels[image_id]) != frozen_split_labels[image_id]
            ]
            if split_mismatched:
                raise RuntimeError(
                    f"{split}: VinDataset labels differ from the frozen wide manifest "
                    f"for {len(split_mismatched)} ids, e.g. {split_mismatched[:5]}"
                )
            split_datasets.append(split_ds)
            ids.extend(split_ids)
            sources.extend([f"vindr_wide_{split}"] * len(split_ids))
            expected.extend(int(split_ds.labels[image_id]) for image_id in split_ids)
            split_values.extend([split] * len(split_ids))
            label_any_values.extend(int(value) for value in part["label_any"])
        dataset = ConcatDataset(split_datasets)
        # VinDataset parses its manifest in __init__; the temporary views can go now.
        shutil.rmtree(split_dir, ignore_errors=True)
        labels = np.asarray(expected, dtype=int)
        extra_columns = [
            (2, "split", split_values),
            (4, "label_any", label_any_values),
        ]
        label_columns = ["label", "label_any"]
    elif name == "ptx498":
        # §4.4 E3: OOD cohort only; every case is a pneumothorax positive.
        dataset = OODTestDataset(img_size=img_size, transform=transform)
        ids = [str(value) for value in dataset.image_ids]
        sources = ["ptx498"] * len(ids)
        labels = np.ones(len(ids), dtype=int)
    else:
        raise ValueError(
            "Invalid validation mode: Choose one of " + ", ".join(COHORTS)
        )
    return Cohort(
        dataset=dataset,
        ids=ids,
        labels=labels,
        sources=sources,
        extra_columns=extra_columns,
        label_columns=label_columns,
    )
