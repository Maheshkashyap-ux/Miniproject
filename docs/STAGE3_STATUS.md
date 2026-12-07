# Stage 3 Status

## Completed

- Verified and corrected the 52-record discrepancy.
- Added 2,508 Lower Limb binary segmentation pairs after exact duplicate removal.
- Kept 52 binary CO2 pairs.
- Implemented 2560-record segmentation manifests.
- Implemented classification and segmentation PyTorch datasets.
- Implemented Dice-BCE loss and segmentation metrics.
- Implemented classification and segmentation training scripts.
- Implemented test-set evaluation scripts.
- Completed one ResNet-18 CPU training epoch and evaluated it on 790 untouched test images.
- Implemented inference service and upload API foundations.

## Blocked or incomplete

- Segmentation checkpoint and test metrics remain pending; the one-epoch CPU attempt did not complete within the bounded run window.
- The Lower Limb mask threshold is 127 and remains a documented preprocessing convention, not a source-provided binary annotation specification.
- Full longitudinal repeated-observation training is unavailable because no genuine longitudinal dataset was found.
- No clinical validation or webcam hardware integration is claimed.
