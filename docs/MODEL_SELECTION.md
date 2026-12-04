# Model Readiness and Selection

## Current status

Full model training is blocked because no actual dataset files or validated annotations are present.

## Recommended candidates

- Segmentation: U-Net first; DeepLabV3+ and Attention U-Net as comparisons. MobileNetV3 or EfficientNet can be used as efficient encoders.
- Classification: EfficientNet-B0 or MobileNetV3 only if validated category labels exist.
- Temporal modelling: GRU/LSTM or CNN+GRU only with genuine repeated observations, patient identifiers, and reliable dates.
- Detection: YOLO only with valid bounding-box annotations or a separately documented pseudo-box strategy.

## Dataset-dependent conclusions

- Lower Limb V3: task support is unknown until local annotations are inspected.
- EBIS: task support is unknown until documentation and metadata are inspected.
- SurgWound: JSON records may support language/visual QA analysis, but not segmentation unless documented image-mask data exists.
- CO2Wounds: segmentation feasibility is determined by confirmed JPEG-to-Mask pairs and mask validity.

## Clinical boundary

Wound area and trend outputs are image-derived measurements, not diagnosis or medically validated healing conclusions.
