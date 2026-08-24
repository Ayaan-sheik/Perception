# Camera Motion Analysis (Task 3.5.2)

Video: `videos/robosub_test_holdout.mp4` — 100 frames processed, native FPS 10.0

## Frame-to-frame global motion (sparse LK + RANSAC affine)

- pairs measured: 37 / 99 valid (5 failed to estimate, 57 rejected as physically implausible: translation > frame diagonal (800px) or RANSAC inlier ratio < 20%)
- median translation: 52.2 px/frame
- p90 translation: 222.0 px/frame
- p95 translation: 309.3 px/frame
- max translation: 558.5 px/frame
- median rotation: 0.64 deg/frame
- p95 |rotation|: 6.31 deg/frame
- median scale: 1.058
- mean RANSAC inlier ratio: 35.7%

## Detected object box sizes (same run, conf=0.10)

- n boxes: 179
- median width: 37.6 px, median height: 54.6 px
- p25 width: 26.0 px

## Interpretation

Median frame-to-frame translation (52.2 px) is 1.39x the median detection box width (37.6 px).
This is large relative to object size: a plain constant-velocity IoU tracker's one-frame-ahead prediction will commonly miss the true box location by more than half a box width, which is consistent with IoU collapsing toward 0 between consecutive frames and explains the observed track fragmentation.

**Caveat**: sparse LK + RANSAC only produced a plausible global-motion estimate on 37% of frame pairs; the rest were rejected as physically implausible (the raw, ungated median translation was inflated to 105px and the max reached 5562px in a 640x480 frame — an impossible single-frame displacement). This means sparse-feature global motion estimation itself is unreliable on a large fraction of this footage (likely low-texture/turbid frames or fast motion blur breaking correspondence), independent of whether GMC would otherwise help. Any GMC estimator promoted for this footage MUST have working validity gating (Task 3.5.9) and a safe fallback, and its real-world coverage should be judged by measured valid-frame percentage, not assumed.
