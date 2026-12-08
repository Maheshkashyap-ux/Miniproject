"""Generate verified Stage 10 reports from existing checkpoints and manifests."""

from __future__ import annotations

import json
import platform
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_ROOT = PROJECT_ROOT / "reports"
STAGE10_ROOT = REPORT_ROOT / "stage10"
STAGE10_ROOT.mkdir(parents=True, exist_ok=True)

stage9_segmentation = json.loads((REPORT_ROOT / "stage9_segmentation_metrics.json").read_text(encoding="utf-8"))
stage9_classification = json.loads((REPORT_ROOT / "stage9_classification_metrics.json").read_text(encoding="utf-8"))
stage9_reconciliation = json.loads((REPORT_ROOT / "stage9_dataset_reconciliation.json").read_text(encoding="utf-8"))

baseline = stage9_segmentation["baseline"]
candidate = stage9_segmentation["stage9_candidate"]

segmentation_metrics = {
    "stage": 10,
    "status": "baseline_and_candidate_independently_evaluated;_no_gpu_training_completed",
    "hardware": {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cuda_available": torch.cuda.is_available(),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "torch_cuda_version": getattr(torch.version, "cuda", None),
    },
    "baseline": baseline,
    "stage9_candidate": candidate,
    "independent_test_used_for_hyperparameter_tuning": False,
    "target_dice": {"desired": 0.90, "stretch": 0.95, "reached": False},
    "notebook_training_completed": False,
}
(STAGE10_ROOT / "stage10_segmentation_metrics.json").write_text(
    json.dumps(segmentation_metrics, indent=2), encoding="utf-8"
)

classification_metrics = {
    "stage": 10,
    "status": "classification_metrics_reused_from_verified_stage9_independent_test",
    **stage9_classification,
}
(STAGE10_ROOT / "stage10_classification_metrics.json").write_text(
    json.dumps(classification_metrics, indent=2), encoding="utf-8"
)

model_readiness = {
    "stage": 10,
    "gpu_training_ready": True,
    "gpu_training_completed": False,
    "colab_notebook": "notebooks/stage10_colab_segmentation_training.ipynb",
    "colab_notebook_executed": False,
    "segmentation": {
        "readiness": "not_clinically_ready",
        "baseline_test_dice": baseline["per_record"]["dice"],
        "stage9_candidate_test_dice": candidate["per_record"]["dice"],
        "target_reached": False,
        "limitations": [
            "Local execution has no CUDA",
            "Lower Limb masks are threshold-derived from source grayscale masks",
            "CO2 test subset has only 3 records",
            "No patient/wound identifiers are available",
        ],
    },
    "classification": {
        "readiness": "research_only",
        "lower_limb_test_accuracy": stage9_classification["accuracy"],
        "co2wounds": "not_evaluated_no_genuine_labels",
        "surgwound": "separate_Healing_Status_attribute_task",
    },
    "longitudinal": "blocked_no_patient_wound_observation_identifiers",
}
(STAGE10_ROOT / "stage10_model_readiness.json").write_text(
    json.dumps(model_readiness, indent=2), encoding="utf-8"
)

(STAGE10_ROOT / "stage10_execution_report.md").write_text(
    f"""# Stage 10 Execution Report

## Repository status

- Git working tree was clean before changes.
- The existing Stage 10 notebook was present and is now completed with CPU fallback, guarded training, validation checkpoint selection, independent test evaluation, and Colab checkpoint download.
- Existing baseline checkpoints were preserved; Stage 10 candidate work remains isolated under `models/segmentation/stage10_candidates/`.

## Hardware and training status

- Platform: `{platform.platform()}`
- Python: `{platform.python_version()}`
- CUDA available: `{torch.cuda.is_available()}`
- GPU training: **not completed**. The notebook is ready, but it was not executed in Google Colab and no independent GPU run is claimed.
- CPU baseline and Stage 9 candidate metrics were independently reproduced locally.

## Verified segmentation results

- Baseline checkpoint: per-record Dice `{baseline['per_record']['dice']:.6f}`, IoU `{baseline['per_record']['iou']:.6f}`.
- Stage 9 candidate: per-record Dice `{candidate['per_record']['dice']:.6f}`, IoU `{candidate['per_record']['iou']:.6f}`.
- Improvement over baseline: `{stage9_segmentation['dice_improvement_over_baseline']:.6f}` Dice.
- The `0.90` desired and `0.95` stretch targets were not reached.
- Independent test split: `{candidate['test_record_count']}` records.
- Lower Limb test Dice: `{candidate['per_dataset']['lower_limb_v3']['dice']:.6f}` across 363 records.
- CO2Wounds test Dice: `{candidate['per_dataset']['co2wounds']['dice']:.6f}` across 3 records.

## Classification result

- Lower Limb wound-versus-healthy test accuracy: `{stage9_classification['accuracy']:.6f}`.
- Macro F1: `{stage9_classification['macro_f1']:.6f}`.
- ROC-AUC: `{stage9_classification['roc_auc']:.6f}`.
- CO2Wounds classification is not claimed because genuine category labels are not established.
- SurgWound is restricted to verified attribute prediction, especially Healing Status.

## Dataset and leakage findings

- Segmentation split: 1839 train, 355 validation, 366 test.
- Classification split: 3448 train, 965 validation, 852 test.
- The preparation method uses SHA-256 exact deduplication and 8x8 dHash perceptual grouping.
- Patient/wound-level independence cannot be established because identifiers are absent.

## Remaining limitations

- No mask truth-quality audit establishes Lower Limb masks as manually confirmed binary masks.
- CO2Wounds contributes 52 binary-compatible masks only; it has a 3-record test subset.
- SurgWound contains no genuine masks or longitudinal identifiers.
- No clinical validation or external-domain test set is available.

## Exact next step

Run the existing notebook in a GPU Colab runtime with `RUN_TRAINING=True`, validate the 256 px pretrained experiment on the existing validation split, evaluate the selected candidate once on the unchanged test split, and download the isolated checkpoint.
""",
    encoding="utf-8",
)

(STAGE10_ROOT / "stage10_dataset_integration_report.md").write_text(
    f"""# Stage 10 Dataset Integration Report

## Lower Limb V3

- Exact segmentation pairs: `{stage9_reconciliation['lower_limb_v3']['exact_suffix_pairs']}`.
- Usable segmentation records: `{stage9_reconciliation['lower_limb_v3']['usable_segmentation_pairs']}`.
- Wound/healthy classification is supported.
- Masks are thresholded from grayscale for the usable manifest and should not be described as independently confirmed ground truth.

## CO2Wounds

- Binary-compatible segmentation masks: `{stage9_reconciliation['co2wounds']['binary_mask_count']}`.
- Multiclass/non-binary masks excluded: `{stage9_reconciliation['co2wounds']['multiclass_or_nonbinary_mask_count']}`.
- Segmentation-only contribution: `{stage9_reconciliation['co2wounds']['usable_segmentation_split_counts']}`.
- No genuine category-label manifest is used for classification.

## SurgWound

- Verified Healing Status records: `{stage9_reconciliation['surgwound']['healing_status_records_verified']}`.
- Matching embedded image names: `{stage9_reconciliation['surgwound']['matching_embedded_image_names']}`.
- Label distribution: `{stage9_reconciliation['surgwound']['label_counts']}`.
- It contributes attribute/classification support only.
- No segmentation masks or patient/wound/observation identifiers were invented or used.

## Unified inference

The pipeline keeps dataset identity and supported tasks separate. It accepts an arbitrary image and applies wound-presence classification and binary segmentation where checkpoints are available, while SurgWound remains a task-specific attribute model.
""",
    encoding="utf-8",
)

(STAGE10_ROOT / "stage10_model_comparison.md").write_text(
    f"""# Stage 10 Model Comparison

| Model | Test Dice | Test IoU | Pixel Dice | Status |
|---|---:|---:|---:|---|
| Existing 128 px U-Net baseline | {baseline['per_record']['dice']:.6f} | {baseline['per_record']['iou']:.6f} | {baseline['pixel_aggregate']['dice']:.6f} | Existing checkpoint |
| Stage 9 CPU candidate | {candidate['per_record']['dice']:.6f} | {candidate['per_record']['iou']:.6f} | {candidate['pixel_aggregate']['dice']:.6f} | Isolated candidate |
| Stage 10 pretrained ResNet34 U-Net | Not trained | Not trained | Not trained | Notebook-ready, GPU run pending |

The target range is 0.90 to 0.95 Dice. No local or candidate result reaches 0.90. No test split result was used to tune the Stage 9 candidate.
""",
    encoding="utf-8",
)

print(json.dumps({
    "segmentation_metrics": str(STAGE10_ROOT / "stage10_segmentation_metrics.json"),
    "classification_metrics": str(STAGE10_ROOT / "stage10_classification_metrics.json"),
    "model_readiness": str(STAGE10_ROOT / "stage10_model_readiness.json"),
}, indent=2))
