import csv
import os
from pathlib import Path
import sys
from time import perf_counter, sleep
import cv2
import numpy as np
from ultralytics import YOLO

# ================= CONFIGURATION =================
MODEL_PATH = "best.pt"                                 # Path to your YOLOv8 / YOLO11 / YOLO26 weights
VIDEO_PATH = Path("Railway_Obstacle_Test_Actual_Footage.mp4")           # Input video file (or 0 for webcam)
OUTPUT_DIR = Path("results_corridor_distance_video")   # Output video + CSV log folder
CONF_THRESH = 0.50
IMG_SIZE = 640
VID_STRIDE = 1                                         # Set to 2 to process every 2nd frame for speed
PREVIEW_WINDOW = "Railway obstacle detection - live"
COLAB_PREVIEW_FPS = 8

# Set to {0} when using your older 2-class best.pt (0 = 'Empty Track', 1 = 'Obstacle')
# Set to set() when using your new single-class best.pt (0 = 'Obstacle')
IGNORE_CLASS_IDS = {}

# Railway & Camera Calibration Parameters (Standard Gauge = 1.435m)
RAIL_GAUGE_M     = 1.435  # Physical rail gauge (meters)
Z_REF_M          = 1.0    # Reference distance (meters) at y = 0.95 * image_height
CLEARANCE_MARGIN = 1.25   # 1.25x rail width covers full train body overhang
# =================================================


def is_heavily_rotated(image_bgr, top_ratio=0.25, dark_thresh=20, dark_border_ratio=0.06):
    """
    Return True if the frame appears ~90 deg / 180 deg / 270 deg rotated or has
    heavy rotation border padding, making upright rail perspective unreliable.
    """
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    b_h = max(2, int(h * dark_border_ratio))
    b_w = max(2, int(w * dark_border_ratio))
    border_dark_ratios = [
        float(np.mean(gray[:b_h, :] < dark_thresh)),
        float(np.mean(gray[-b_h:, :] < dark_thresh)),
        float(np.mean(gray[:, :b_w] < dark_thresh)),
        float(np.mean(gray[:, -b_w:] < dark_thresh)),
    ]
    if max(border_dark_ratios) > 0.12:
        return True

    top_mean = float(np.mean(gray[: int(h * top_ratio), :]))
    bot_mean = float(np.mean(gray[int(h * (1.0 - top_ratio)) :, :]))
    if bot_mean - top_mean > 15.0:
        return True

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    abs_gx = float(np.mean(np.abs(gx)))
    abs_gy = float(np.mean(np.abs(gy)))
    if abs_gy > abs_gx * 1.45:
        return True

    return False


def extract_active_rails(image_bgr):
    """
    Detect left and right running rails of the active ego-track while guaranteeing
    a non-crossing corridor (xl_top < xr_top and xl_bot < xr_bot).
    Returns:
        left_line:  (m, b) where x = m*y + b
        right_line: (m, b) where x = m*y + b
    """
    h, w = image_bgr.shape[:2]
    y_top = int(h * 0.42)
    y_bot = float(h)

    fb_left = (-0.25, w * 0.44)
    fb_right = (0.25, w * 0.56)

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(blur)
    edges = cv2.Canny(enhanced, 60, 160)

    mask = np.zeros_like(edges)
    roi_poly = np.array([[
        (int(w * 0.15), h),
        (int(w * 0.32), y_top),
        (int(w * 0.68), y_top),
        (int(w * 0.85), h)
    ]], dtype=np.int32)
    cv2.fillPoly(mask, roi_poly, 255)
    masked_edges = cv2.bitwise_and(edges, mask)

    lines = cv2.HoughLinesP(
        masked_edges,
        rho=1,
        theta=np.pi / 180,
        threshold=45,
        minLineLength=int(h * 0.12),
        maxLineGap=int(h * 0.06)
    )

    left_candidates = []
    right_candidates = []
    center_x = w / 2.0

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            if abs(y2 - y1) < 15:
                continue

            m = (x2 - x1) / float(y2 - y1)
            b = x1 - m * y1
            x_bottom = m * y_bot + b
            x_top_pt = m * y_top + b
            length = np.hypot(x2 - x1, y2 - y1)

            if (w * 0.15 < x_bottom < center_x) and (x_top_pt < center_x) and (-0.75 < m < -0.12):
                left_candidates.append((m, b, length))
            elif (center_x < x_bottom < w * 0.85) and (x_top_pt > center_x) and (0.12 < m < 0.75):
                right_candidates.append((m, b, length))

    left_line = (
        (
            float(np.average([c[0] for c in left_candidates], weights=[c[2] for c in left_candidates])),
            float(np.average([c[1] for c in left_candidates], weights=[c[2] for c in left_candidates])),
        )
        if left_candidates else fb_left
    )

    right_line = (
        (
            float(np.average([c[0] for c in right_candidates], weights=[c[2] for c in right_candidates])),
            float(np.average([c[1] for c in right_candidates], weights=[c[2] for c in right_candidates])),
        )
        if right_candidates else fb_right
    )

    xl_top = left_line[0] * y_top + left_line[1]
    xr_top = right_line[0] * y_top + right_line[1]
    xl_bot = left_line[0] * y_bot + left_line[1]
    xr_bot = right_line[0] * y_bot + right_line[1]

    min_gap_px = w * 0.04
    if not (xl_top + min_gap_px < xr_top and xl_bot + min_gap_px < xr_bot):
        return fb_left, fb_right

    return left_line, right_line


def get_corridor_bounds_at_y(y, left_line, right_line):
    """Return left_x, right_x, and gauge pixel width at vertical coordinate y."""
    m_l, b_l = left_line
    m_r, b_r = right_line
    x_left = m_l * y + b_l
    x_right = m_r * y + b_r
    gauge_px = max(4.0, x_right - x_left)
    return x_left, x_right, gauge_px


def estimate_distance_m(y_bottom, img_height, left_line, right_line):
    """
    Estimate longitudinal distance Z (meters) using inverse rail-gauge perspective:
        Z = Z_ref * (w_gauge_ref / w_gauge_at_y)
    """
    _, _, w_ref_px = get_corridor_bounds_at_y(img_height * 0.95, left_line, right_line)
    _, _, w_obs_px = get_corridor_bounds_at_y(y_bottom, left_line, right_line)
    distance_m = Z_REF_M * (w_ref_px / w_obs_px)
    return round(float(distance_m), 1)


def draw_corridor(frame, left_line, right_line):
    """Draw semi-transparent green safety corridor on a video frame."""
    h = frame.shape[0]
    y_top = int(h * 0.42)
    y_bot = h

    xl_top, xr_top, _ = get_corridor_bounds_at_y(y_top, left_line, right_line)
    xl_bot, xr_bot, _ = get_corridor_bounds_at_y(y_bot, left_line, right_line)

    overlay = frame.copy()
    corridor_pts = np.array([
        [int(xl_bot), y_bot],
        [int(xl_top), y_top],
        [int(xr_top), y_top],
        [int(xr_bot), y_bot]
    ], dtype=np.int32)
    cv2.fillPoly(overlay, [corridor_pts], (0, 200, 0))
    frame = cv2.addWeighted(overlay, 0.22, frame, 0.78, 0)
    cv2.polylines(frame, [corridor_pts], isClosed=True, color=(0, 255, 0), thickness=2)
    return frame


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    source = 0 if str(VIDEO_PATH) == "0" else str(VIDEO_PATH)

    cap = cv2.VideoCapture(source)
    try:
        if not cap.isOpened():
            raise FileNotFoundError(f"Could not open video source: {VIDEO_PATH}")
        fps = cap.get(cv2.CAP_PROP_FPS)
    finally:
        cap.release()
    if not np.isfinite(fps) or fps <= 0:
        fps = 25.0
    out_fps = max(1.0, fps / max(1, VID_STRIDE))
    source_name = "webcam" if source == 0 else Path(source).stem
    video_out_path = OUTPUT_DIR / f"annotated_{source_name}.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    in_colab = "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ
    if in_colab:
        from IPython.display import Image, display
        print("Live preview below. Stop the cell to finish and save the captured results.", flush=True)
    else:
        print("Live preview starting. Click the window and press Q or Esc to stop and save.", flush=True)

    model = YOLO(MODEL_PATH)
    records = []
    unique_hazard_ids = set()
    unique_safe_ids = set()
    skipped_rotated_frames = 0
    processed_frames = 0

    # stream=True keeps memory bounded across long video clips; persist=True keeps track IDs
    results_gen = model.track(
        source=source,
        conf=CONF_THRESH,
        imgsz=IMG_SIZE,
        vid_stride=VID_STRIDE,
        persist=True,
        stream=True,
        verbose=False,
    )

    csv_path = OUTPUT_DIR / "video_distance_evaluation_log.csv"
    fieldnames = [
        "frame_idx", "timestamp_sec", "track_id", "class_id", "confidence",
        "zone", "distance_m", "x_contact_px", "y_contact_px", "gauge_px"
    ]
    writer_vid = None
    display_handle = None
    next_preview_at = 0.0
    window_open = False

    try:
        if not in_colab:
            try:
                cv2.namedWindow(PREVIEW_WINDOW, cv2.WINDOW_NORMAL)
            except cv2.error as error:
                raise RuntimeError("The live window needs desktop Python with GUI-enabled OpenCV.") from error
            window_open = True
        with open(csv_path, "w", newline="", encoding="utf-8", buffering=1) as f:
            writer_csv = csv.DictWriter(f, fieldnames=fieldnames)
            writer_csv.writeheader()
            frame_start = perf_counter()

            for frame_idx, res in enumerate(results_gen):
                frame = res.orig_img.copy()
                if writer_vid is None:
                    height, width = frame.shape[:2]
                    writer_vid = cv2.VideoWriter(str(video_out_path), fourcc, out_fps, (width, height))
                    if not writer_vid.isOpened():
                        raise OSError(f"Could not open output video: {video_out_path}")

                if is_heavily_rotated(frame):
                    skipped_rotated_frames += 1
                    cv2.putText(
                        frame, "SKIPPED (ROTATED FRAME)", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 215, 255), 2
                    )
                else:
                    left_line, right_line = extract_active_rails(frame)
                    frame = draw_corridor(frame, left_line, right_line)

                    boxes = res.boxes
                    track_ids = (
                        boxes.id.int().tolist()
                        if (boxes is not None and boxes.id is not None)
                        else [None] * (len(boxes) if boxes is not None else 0)
                    )

                    if boxes is not None:
                        for box, track_id in zip(boxes, track_ids):
                            cls_id = int(box.cls[0])
                            if cls_id in IGNORE_CLASS_IDS:
                                continue

                            x1, y1, x2, y2 = box.xyxy[0].tolist()
                            conf = float(box.conf[0])

                            x_contact = 0.5 * (x1 + x2)
                            y_contact = y2

                            xl_obs, xr_obs, gauge_px = get_corridor_bounds_at_y(y_contact, left_line, right_line)
                            half_clearance = 0.5 * gauge_px * CLEARANCE_MARGIN
                            track_center = 0.5 * (xl_obs + xr_obs)
                            in_danger_zone = abs(x_contact - track_center) <= half_clearance

                            dist_m = estimate_distance_m(y_contact, frame.shape[0], left_line, right_line)

                            if in_danger_zone:
                                color = (0, 0, 255)
                                zone_label = "HAZARD"
                                if track_id is not None:
                                    unique_hazard_ids.add(track_id)
                            else:
                                color = (255, 165, 0)
                                zone_label = "SAFE"
                                if track_id is not None:
                                    unique_safe_ids.add(track_id)

                            id_str = f"ID:{track_id} " if track_id is not None else ""
                            status = f"{id_str}{zone_label} {dist_m}m ({conf:.2f})"
                            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                            cv2.circle(frame, (int(x_contact), int(y_contact)), 5, color, -1)
                            cv2.putText(
                                frame, status, (int(x1), max(20, int(y1) - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2
                            )

                            record = {
                                "frame_idx": frame_idx,
                                "timestamp_sec": round(frame_idx / out_fps, 2),
                                "track_id": track_id if track_id is not None else -1,
                                "class_id": cls_id,
                                "confidence": round(conf, 4),
                                "zone": zone_label,
                                "distance_m": dist_m,
                                "x_contact_px": round(x_contact, 1),
                                "y_contact_px": round(y_contact, 1),
                                "gauge_px": round(gauge_px, 1),
                            }
                            records.append(record)
                            writer_csv.writerow(record)

                writer_vid.write(frame)
                processed_frames += 1
                if in_colab:
                    now = perf_counter()
                    if now >= next_preview_at:
                        encoded, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
                        if encoded:
                            preview = Image(data=jpeg.tobytes())
                            if display_handle is None:
                                display_handle = display(preview, display_id=True)
                            else:
                                display_handle.update(preview)
                        next_preview_at = now + 1 / COLAB_PREVIEW_FPS
                    delay = 1 / out_fps - (perf_counter() - frame_start)
                    if source != 0 and delay > 0:
                        sleep(delay)
                else:
                    cv2.imshow(PREVIEW_WINDOW, frame)
                    delay_ms = 1 if source == 0 else max(1, round(1000 * (1 / out_fps - (perf_counter() - frame_start))))
                    key = cv2.waitKey(delay_ms) & 0xFF
                    if key in (ord("q"), ord("Q"), 27):
                        break
                    try:
                        if cv2.getWindowProperty(PREVIEW_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                            break
                    except cv2.error:
                        break
                frame_start = perf_counter()
    except KeyboardInterrupt:
        print("\nStopped by user. Finalizing the files.")
    finally:
        try:
            if writer_vid is not None:
                writer_vid.release()
        finally:
            results_gen.close()
            if window_open:
                cv2.destroyAllWindows()

    total_det = len(records)
    hazards = [r for r in records if r["zone"] == "HAZARD"]
    safe_det = [r for r in records if r["zone"] == "SAFE"]
    reduction_pct = (len(safe_det) / total_det * 100.0) if total_det else 0.0

    print("\n================ VIDEO EVALUATION SUMMARY ================")
    print(f"Processed Frames          : {processed_frames} (Skipped Rotated: {skipped_rotated_frames})")
    print(f"Total Frame Detections    : {total_det}")
    print(f"On-Track Detections       : {len(hazards)} (Unique Track IDs: {len(unique_hazard_ids)})")
    print(f"Off-Track Detections      : {len(safe_det)} (Unique Track IDs: {len(unique_safe_ids)})")
    print(f"Off-Track Filtered Rate   : {reduction_pct:.1f}%")
    if records:
        dists = [r["distance_m"] for r in records]
        print(f"Estimated Distance Range  : {min(dists):.1f}m - {max(dists):.1f}m (Mean: {np.mean(dists):.1f}m)")
    if processed_frames:
        print(f"Annotated Video Saved To  : {video_out_path}")
    else:
        print("No frames were written to the annotated video.")
    print(f"Evaluation CSV Saved To   : {csv_path}")
    print("==========================================================")


if __name__ == "__main__":
    main()