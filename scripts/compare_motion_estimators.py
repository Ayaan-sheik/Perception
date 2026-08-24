"""Phase 3.5 Task 3.5.3 — offline, quantitative comparison of candidate lightweight global
motion estimators on the real holdout footage, before picking one to integrate.

Evaluates four methods, all producing a 2D affine (translation + rotation + uniform scale)
frame-to-frame transform:

  sparse_lk    goodFeaturesToTrack + calcOpticalFlowPyrLK + RANSAC affine
  orb          ORB features + BFMatcher(Hamming) + RANSAC affine
  ecc          cv2.findTransformECC (Euclidean: translation + rotation)
  phase_corr   cv2.phaseCorrelate (translation only, no rotation)

Reports, per method: % of frame pairs producing a valid estimate (per each method's own
validity gate), mean/p95 latency, and median estimated translation — this is a measurement
tool for method SELECTION, not the production estimator interface (that's
perception/tracking/motion/, built after a method is chosen).

    .venv-perception/bin/python scripts/compare_motion_estimators.py \
        --video videos/robosub_test_holdout.mp4
"""

import argparse
import statistics
import time

import cv2
import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--video", default="videos/robosub_test_holdout.mp4")
    p.add_argument("--max-frames", type=int, default=100)
    return p.parse_args()


FRAME_DIAG = None  # set in main()
MIN_INLIER_RATIO = 0.2


def decompose_affine(M):
    dx, dy = M[0, 2], M[1, 2]
    a, b, c, d = M[0, 0], M[0, 1], M[1, 0], M[1, 1]
    translation = (dx ** 2 + dy ** 2) ** 0.5
    rotation_deg = float(np.degrees(np.arctan2(c, a)))
    scale = ((a * a + c * c) ** 0.5 + (b * b + d * d) ** 0.5) / 2.0
    return translation, rotation_deg, scale


def plausible(translation):
    return np.isfinite(translation) and 0 <= translation <= FRAME_DIAG


def run_sparse_lk(prev_gray, gray):
    feats = cv2.goodFeaturesToTrack(prev_gray, maxCorners=200, qualityLevel=0.01, minDistance=7)
    if feats is None or len(feats) < 10:
        return None
    next_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, feats, None)
    if next_pts is None:
        return None
    status = status.reshape(-1).astype(bool)
    prev_pts, next_pts = feats[status], next_pts[status]
    if len(prev_pts) < 10:
        return None
    M, inliers = cv2.estimateAffinePartial2D(prev_pts, next_pts, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if M is None:
        return None
    ratio = float(inliers.sum()) / len(prev_pts) if inliers is not None else 0.0
    t, r, s = decompose_affine(M)
    if ratio < MIN_INLIER_RATIO or not plausible(t):
        return None
    return t, r, s


_ORB = cv2.ORB_create(nfeatures=500)
_BF = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)


def run_orb(prev_gray, gray):
    kp1, des1 = _ORB.detectAndCompute(prev_gray, None)
    kp2, des2 = _ORB.detectAndCompute(gray, None)
    if des1 is None or des2 is None or len(kp1) < 10 or len(kp2) < 10:
        return None
    matches = _BF.knnMatch(des1, des2, k=2)
    # guard against ragged knnMatch output when a descriptor has <2 neighbors
    good = []
    for pair in matches:
        if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
            good.append(pair[0])
    if len(good) < 10:
        return None
    src = np.float32([kp1[m.queryIdx].pt for m in good])
    dst = np.float32([kp2[m.trainIdx].pt for m in good])
    M, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if M is None:
        return None
    ratio = float(inliers.sum()) / len(good) if inliers is not None else 0.0
    t, r, s = decompose_affine(M)
    if ratio < MIN_INLIER_RATIO or not plausible(t):
        return None
    return t, r, s


def run_ecc(prev_gray, gray):
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-4)
    try:
        small_prev = cv2.resize(prev_gray, (160, 120))
        small_cur = cv2.resize(gray, (160, 120))
        _cc, warp = cv2.findTransformECC(
            small_prev.astype(np.float32) / 255.0,
            small_cur.astype(np.float32) / 255.0,
            warp,
            cv2.MOTION_EUCLIDEAN,
            criteria,
        )
    except cv2.error:
        return None
    scale_x = prev_gray.shape[1] / 160.0
    dx, dy = warp[0, 2] * scale_x, warp[1, 2] * scale_x
    t = (dx ** 2 + dy ** 2) ** 0.5
    r = float(np.degrees(np.arctan2(warp[1, 0], warp[0, 0])))
    if not plausible(t):
        return None
    return t, r, 1.0


def run_phase_corr(prev_gray, gray):
    p32 = prev_gray.astype(np.float32)
    c32 = gray.astype(np.float32)
    (dx, dy), response = cv2.phaseCorrelate(p32, c32)
    t = (dx ** 2 + dy ** 2) ** 0.5
    if response < 0.05 or not plausible(t):
        return None
    return t, 0.0, 1.0


METHODS = {
    "sparse_lk": run_sparse_lk,
    "orb": run_orb,
    "ecc": run_ecc,
    "phase_corr": run_phase_corr,
}


def main():
    global FRAME_DIAG
    args = parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"could not open {args.video!r}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    FRAME_DIAG = (w ** 2 + h ** 2) ** 0.5

    frames = []
    n = 0
    while n < args.max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        n += 1
    cap.release()

    results = {name: {"translations": [], "latencies_ms": [], "valid": 0, "total": 0} for name in METHODS}

    for i in range(1, len(frames)):
        prev_gray, gray = frames[i - 1], frames[i]
        for name, fn in METHODS.items():
            r = results[name]
            r["total"] += 1
            t0 = time.perf_counter()
            out = fn(prev_gray, gray)
            r["latencies_ms"].append((time.perf_counter() - t0) * 1000.0)
            if out is not None:
                r["valid"] += 1
                r["translations"].append(out[0])

    print(f"video: {args.video}, {len(frames)} frames, frame_diag={FRAME_DIAG:.0f}px\n")
    header = f"{'method':<12} {'valid%':>8} {'mean_ms':>9} {'p95_ms':>8} {'median_px':>10}"
    print(header)
    print("-" * len(header))
    for name, r in results.items():
        valid_pct = r["valid"] / r["total"] if r["total"] else 0.0
        lat = sorted(r["latencies_ms"])
        p95 = lat[min(int(len(lat) * 0.95), len(lat) - 1)] if lat else float("nan")
        median_t = statistics.median(r["translations"]) if r["translations"] else float("nan")
        print(f"{name:<12} {valid_pct:>7.1%} {statistics.mean(lat):>9.3f} {p95:>8.3f} {median_t:>10.1f}")


if __name__ == "__main__":
    main()
