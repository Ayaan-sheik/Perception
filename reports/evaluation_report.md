# Evaluation Report — v1_stratified

Weights: `training/v1_stratified/weights/best.pt`  
Split: `test`  
Eval wall time: 16.2s

## Aggregate metrics

- mAP50: **0.6621**
- mAP50-95: **0.4492**
- Precision (mean): 0.7176
- Recall (mean): 0.6202

## Per-class AP

| class | AP50 | AP50-95 |
|---|---|---|
| gate | 0.8361 | 0.4992 |
| buoy | 0.9926 | 0.7341 |
| bins | 0.0191 | 0.0038 |
| torpedo_board | 0.8006 | 0.5597 |

## Inference speed (this machine: RTX 4050)

- Preprocess: 0.60 ms/image
- Inference: 3.46 ms/image
- Postprocess: 0.39 ms/image
- Total: 4.44 ms/image (~225.1 FPS, PyTorch, batch=1, RTX 4050)
