# Stage 10 Model Comparison

| Model | Test Dice | Test IoU | Pixel Dice | Status |
|---|---:|---:|---:|---|
| Existing 128 px U-Net baseline | 0.409050 | 0.285448 | 0.456992 | Existing checkpoint |
| Stage 9 CPU candidate | 0.490364 | 0.353658 | 0.535323 | Isolated candidate |
| Stage 10 pretrained ResNet34 U-Net | Not trained | Not trained | Not trained | Notebook-ready, GPU run pending |

The target range is 0.90 to 0.95 Dice. No local or candidate result reaches 0.90. No test split result was used to tune the Stage 9 candidate.
