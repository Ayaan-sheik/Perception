# Evaluation Report — v2_clean_synthetic

Weights: `training/v2_clean_synthetic/weights/best.pt`  
Split: `test`  
Eval wall time: 22.8s

## Aggregate metrics

- mAP50: **0.6068**
- mAP50-95: **0.4146**
- Precision (mean): 0.6333
- Recall (mean): 0.5790

## Per-class AP

| class | AP50 | AP50-95 |
|---|---|---|
| gate | 0.7783 | 0.4280 |
| buoy | 0.9880 | 0.7394 |
| bins | 0.0000 | 0.0000 |
| torpedo_board | 0.6611 | 0.4909 |

## Inference speed (this machine: RTX 4050)

- Preprocess: 0.64 ms/image
- Inference: 3.88 ms/image
- Postprocess: 0.70 ms/image
- Total: 5.22 ms/image (~191.5 FPS, PyTorch, batch=1, RTX 4050)
