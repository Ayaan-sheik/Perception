"""
Week 1 — AUV Perception: live capture + basic OpenCV pipeline.

Run:  python week1_perception.py
Keys: 1=raw  2=grayscale  3=Gaussian blur  4=Canny edges  c=toggle contour overlay  q=quit

--------------------------------------------------------------------------------------
NOTES FOR WHEN THIS SWAPS TO THE REAL UNDERWATER CAMERA
--------------------------------------------------------------------------------------
- Color shift: water absorbs red/warm wavelengths first, so underwater footage skews
  blue/green even in clear conditions. Canny thresholds and any color-based logic tuned
  in air will likely need retuning underwater; consider white balance correction or
  cv2.createCLAHE() on the luminance channel before edge/contour work.
- Backscatter/particulates: suspended sediment shows up as small bright noise blobs,
  which pollutes contour detection. Expect to need a larger blur kernel and/or
  cv2.morphologyEx (open/close) to clean up the binary edge mask before findContours.
- Lower FPS: USB3 sub cameras over long tethers or bandwidth-limited links can drop FPS
  a lot versus a laptop webcam. The on-screen FPS counter below is exactly the tool to
  catch that early — if FPS craters, try dropping capture resolution via
  cap.set(cv2.CAP_PROP_FRAME_WIDTH/HEIGHT, ...) before optimizing the processing code.
- Capture source will change: on the Jetson/real rig this is often a specific
  /dev/videoN, a different backend, or a GStreamer pipeline string instead of a plain
  webcam index. Keep it as a single named constant (CAPTURE_SOURCE below) so swapping
  it is a one-line change.
--------------------------------------------------------------------------------------
"""

import time

import cv2

# Single named constant so swapping to the underwater camera later is a one-line change
# (e.g. a different /dev/videoN, or a GStreamer pipeline string on the Jetson).
CAPTURE_SOURCE = 0

# Minimum contour area (in pixels) to keep. Filters out tiny noise blobs from Canny output
# that aren't part of any real object — tune this up if backscatter/noise gets worse.
MIN_CONTOUR_AREA = 500


def make_capture(source):
    # cv2.CAP_V4L2 pins the backend to Video4Linux2 explicitly on Linux, rather than
    # letting OpenCV auto-pick one. Auto-pick is normally fine, but pinning avoids
    # occasional backend-selection quirks and makes behavior reproducible across machines.
    cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
    if not cap.isOpened():
        # Fail fast: a silently-unopened capture would otherwise just yield empty frames
        # forever inside the main loop, which is a confusing way to discover the problem.
        raise RuntimeError(f"Could not open capture source {source!r}")
    return cap


def to_grayscale(frame):
    # BGR -> single-channel gray. Required input for GaussianBlur/Canny/findContours below,
    # since edge and contour detection operate on intensity, not color.
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def to_blurred(gray):
    # Gaussian blur suppresses high-frequency sensor noise before edge detection — Canny's
    # gradient calculation is sensitive to noise and produces speckled, broken edges without
    # this step. (5, 5) is a mild kernel; underwater backscatter may need something larger.
    return cv2.GaussianBlur(gray, (5, 5), 0)


def to_edges(blurred):
    # Canny needs two thresholds: below the low value, a gradient is discarded; above the
    # high value, it's kept as a definite edge; in between, it's kept only if it connects to
    # a definite edge (hysteresis). 50/150 is a reasonable starting point for indoor lighting.
    return cv2.Canny(blurred, 50, 150)


def find_contours(edges):
    # RETR_EXTERNAL keeps only outermost contours (ignores nested ones) — enough for finding
    # a single printed shape. CHAIN_APPROX_SIMPLE compresses straight-line segments down to
    # their endpoints instead of storing every point, which is cheaper to draw and store.
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # Drop tiny contours from sensor/edge noise so only real objects get drawn.
    return [c for c in contours if cv2.contourArea(c) > MIN_CONTOUR_AREA]


def draw_fps(frame, fps):
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )


def main():
    cap = make_capture(CAPTURE_SOURCE)

    mode = "1"  # current display mode: '1' raw, '2' gray, '3' blur, '4' canny
    show_contours = False

    prev_time = time.time()
    fps = 0.0
    fps_smoothing = 0.9  # exponential moving average weight; higher = smoother, laggier

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                # A dropped/failed read shouldn't crash the loop — skip this iteration and
                # try again on the next one. Persistent failures here (e.g. a flaky USB3 link)
                # are exactly the kind of thing to watch for with the real sub camera.
                continue

            # --- FPS measurement: timestamp delta between consecutive frames, smoothed with
            # an exponential moving average so the on-screen number doesn't jitter wildly.
            # This measures actual end-to-end pipeline throughput (capture + processing +
            # display), not just how fast the camera can theoretically deliver frames.
            now = time.time()
            instant_fps = 1.0 / (now - prev_time) if now != prev_time else 0.0
            fps = fps_smoothing * fps + (1 - fps_smoothing) * instant_fps
            prev_time = now

            # --- Build the display frame for the current mode.
            gray = to_grayscale(frame)
            if mode == "1":
                display = frame.copy()
            elif mode == "2":
                display = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            elif mode == "3":
                display = cv2.cvtColor(to_blurred(gray), cv2.COLOR_GRAY2BGR)
            else:  # mode == "4"
                edges = to_edges(to_blurred(gray))
                display = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

            # --- Contour overlay: always computed off the full gray->blur->edges pipeline
            # regardless of display mode, so you can see contours on top of the raw feed too.
            if show_contours:
                edges = to_edges(to_blurred(gray))
                contours = find_contours(edges)
                # -1 draws all contours in the list; (0, 0, 255) is red; 2 is line thickness.
                cv2.drawContours(display, contours, -1, (0, 0, 255), 2)

            draw_fps(display, fps)
            cv2.imshow("AUV Perception - Week 1", display)

            # waitKey(1) both drives the GUI event loop (window won't repaint without it)
            # and polls for a keypress within 1ms; & 0xFF masks to the last byte for
            # portable comparison against ord().
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key in (ord("1"), ord("2"), ord("3"), ord("4")):
                mode = chr(key)
            elif key == ord("c"):
                show_contours = not show_contours

    finally:
        # Always release the device and destroy windows, even if an exception broke the
        # loop — an unreleased capture can leave /dev/videoN locked for other processes.
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
