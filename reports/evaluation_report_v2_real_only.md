# Evaluation Report — v2_real_only

Weights: `training/v2_real_only/weights/best.pt`  
Split: `test`  
Eval wall time: 13.9s

## Aggregate metrics

- mAP50: **0.6616**
- mAP50-95: **0.4321**
- Precision (mean): 0.6403
- Recall (mean): 0.6439

## Per-class AP

| class | AP50 | AP50-95 |
|---|---|---|
| gate | 0.8354 | 0.4778 |
| buoy | 0.9902 | 0.7414 |
| bins | 0.0000 | 0.0000 |
| torpedo_board | 0.8206 | 0.5091 |

## Inference speed (this machine: RTX 4050)

- Preprocess: 0.42 ms/image
- Inference: 3.39 ms/image
- Postprocess: 0.28 ms/image
- Total: 4.09 ms/image (~244.6 FPS, PyTorch, batch=1, RTX 4050)
