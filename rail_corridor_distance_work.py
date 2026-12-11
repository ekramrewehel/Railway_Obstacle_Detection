import csv
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

# ================= CONFIGURATION =================
MODEL_PATH = "best.pt"                                # Path to your YOLOv8 / YOLO11 weights
INPUT_DIR  = Path("dataset_clean_split_6cls/val/images")  # Test images folder
OUTPUT_DIR = Path("results_corridor_distance_rock")        # Annotated images + CSV log folder
CONF_THRESH = 0.50

# Set to {0} when using your older 2-class best.pt (0 = 'Empty Track', 1 = 'Obstacle')
# Set to set() when using your new single-class best.pt (0 = 'Obstacle')
IGNORE_CLASS_IDS = {}

# Railway & Camera Calibration Parameters (Standard Gauge = 1.435m)
RAIL_GAUGE_M     = 1.435  # Physical rail gauge (meters)
Z_REF_M          = 1.0    # Reference distance (meters) at y = 0.95 * image_height
CLEARANCE_MARGIN = 1.25   # 1.25x rail width covers full train body overhang
# =================================================


def is_heavily_rotated(image_bgr, top_ratio=0.25, dark_thresh=15, dark_border_ratio=0.05):
    """
    Return True if the image appears rotated (~90 deg / 180 deg) or has heavy
    rotation padding, making standard upright rail perspective unreliable.
    """
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # 1. Check for dark padding bars along edges (from rotation augmentations)
    border_px = max(2, int(min(h, w) * dark_border_ratio))
    top_dark = np.mean(gray[:border_px, :] < dark_thresh)
    bot_dark = np.mean(gray[-border_px:, :] < dark_thresh)
    left_dark = np.mean(gray[:, :border_px] < dark_thresh)
    right_dark = np.mean(gray[:, -border_px:] < dark_thresh)
    if max(top_dark, bot_dark, left_dark, right_dark) > 0.25:
        return True

    # 2. Upright railway scenes typically have brighter sky/horizon in the upper band
    #    than in the lower ballast/track band; if inverted, mean(top) < mean(bottom).
    top_mean = float(np.mean(gray[: int(h * top_ratio), :]))
    bot_mean = float(np.mean(gray[int(h * (1.0 - top_ratio)) :, :]))
    if bot_mean - top_mean > 25.0:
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

    # Safe non-crossing fallback trapezoid (left rail left of right rail at top & bottom)
    fb_left = (-0.25, w * 0.44)
    fb_right = (0.25, w * 0.56)

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Enhance contrast of metallic rails against ballast stones
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(blur)

    edges = cv2.Canny(enhanced, 60, 160)

    # Focus on the lower 60% of the image (track region) and central width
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
            if abs(y2 - y1) < 15:  # Ignore near-horizontal sleepers/ties
                continue

            # Parameterize line as x = m*y + b (avoids vertical slope division by zero)
            m = (x2 - x1) / float(y2 - y1)
            b = x1 - m * y1

            x_bottom = m * y_bot + b
            x_top_pt = m * y_top + b
            length = np.hypot(x2 - x1, y2 - y1)

            # Left rail: left of center at bottom, stays left of center at y_top, slopes inward
            if (w * 0.15 < x_bottom < center_x) and (x_top_pt < center_x) and (-0.75 < m < -0.12):
                left_candidates.append((m, b, length))

            # Right rail: right of center at bottom, stays right of center at y_top, slopes inward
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

    # Hard non-crossing guard at both top and bottom of the corridor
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


def process_image(model, img_path: Path, out_dir: Path):
    """Run rail-corridor extraction, hazard filtering, and distance estimation on one image."""
    img = cv2.imread(str(img_path))
    if img is None:
        return []

    if is_heavily_rotated(img):
        print(f"[SKIPPED - ROTATED] {img_path.name}")
        return []

    h, w = img.shape[:2]
    overlay = img.copy()

    # 1. Extract active rail corridor
    left_line, right_line = extract_active_rails(img)
    y_top = int(h * 0.42)
    y_bot = h

    xl_top, xr_top, _ = get_corridor_bounds_at_y(y_top, left_line, right_line)
    xl_bot, xr_bot, _ = get_corridor_bounds_at_y(y_bot, left_line, right_line)

    # Draw semi-transparent green safety corridor
    #corridor_pts = np.array([
    #    [int(xl_bot), y_bot],
    #    [int(xl_top), y_top],
    #    [int(xr_top), y_top],
    #    [int(xr_bot), y_bot]
    #], dtype=np.int32)
    #cv2.fillPoly(overlay, [corridor_pts], (0, 200, 0))
    #img = cv2.addWeighted(overlay, 0.22, img, 0.78, 0)
    #cv2.polylines(img, [corridor_pts], isClosed=True, color=(0, 255, 0), thickness=2)

    # 2. Run obstacle detection
    results = model.predict(img_path, conf=CONF_THRESH, verbose=False)[0]
    records = []

    for box in results.boxes:
        cls_id = int(box.cls[0])
        if cls_id in IGNORE_CLASS_IDS:
            continue

        x1, y1, x2, y2 = box.xyxy[0].tolist()
        conf = float(box.conf[0])

        # Ground contact point = bottom-center of bounding box
        x_contact = 0.5 * (x1 + x2)
        y_contact = y2

        # Check if obstacle intrudes into the train clearance envelope
        xl_obs, xr_obs, gauge_px = get_corridor_bounds_at_y(y_contact, left_line, right_line)
        half_clearance = 0.5 * gauge_px * CLEARANCE_MARGIN
        track_center = 0.5 * (xl_obs + xr_obs)
        in_danger_zone = abs(x_contact - track_center) <= half_clearance

        # Compute distance in meters
        dist_m = estimate_distance_m(y_contact, h, left_line, right_line)

        if in_danger_zone:
            color = (0, 0, 255)      # Red = Critical On-Track Obstacle
            zone_label = "Obstacle"
        else:
            color = (255, 165, 0)    # Blue/Cyan = Off-Track / Safe
            zone_label = "SAFE"

        status = f"{results.names[cls_id]} {zone_label} {dist_m}m ({conf:.2f})"
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        cv2.circle(img, (int(x_contact), int(y_contact)), 5, color, -1)
        cv2.putText(
            img, status, (int(x1), max(20, int(y1) - 8)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2
        )

        records.append({
            "filename": img_path.name,
            "class_id": cls_id,
            "confidence": round(conf, 4),
            "zone": zone_label,
            "distance_m": dist_m,
            "x_contact_px": round(x_contact, 1),
            "y_contact_px": round(y_contact, 1),
            "gauge_px": round(gauge_px, 1),
        })

    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / img_path.name), img)
    return records


def main():
    model = YOLO(MODEL_PATH)
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = sorted([p for p in INPUT_DIR.iterdir() if p.suffix.lower() in valid_exts])
    print(f"Processing {len(images)} test images...")

    all_records = []
    for img_path in images:
        all_records.extend(process_image(model, img_path, OUTPUT_DIR))

    # Write CSV log for paper evaluation & sleeper-spacing MAE calculation
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / "distance_evaluation_log.csv"
    fieldnames = [
        "filename", "class_id", "confidence", "zone",
        "distance_m", "x_contact_px", "y_contact_px", "gauge_px"
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_records)

    # Print paper-ready summary metrics
    total_obs = len(all_records)
    hazards = [r for r in all_records if r["zone"] == "HAZARD"]
    safe_obs = [r for r in all_records if r["zone"] == "SAFE"]
    reduction_pct = (len(safe_obs) / total_obs * 100.0) if total_obs else 0.0

    print("\n================ EVALUATION SUMMARY ================")
    print(f"Total Obstacle Detections : {total_obs}")
    print(f"On-Track Hazards (HAZARD) : {len(hazards)}")
    print(f"Off-Track Filtered (SAFE) : {len(safe_obs)} ({reduction_pct:.1f}% false-alarm reduction)")
    if all_records:
        dists = [r["distance_m"] for r in all_records]
        print(f"Estimated Distance Range  : {min(dists):.1f}m - {max(dists):.1f}m (Mean: {np.mean(dists):.1f}m)")
    print(f"Annotated Images Saved To : {OUTPUT_DIR}")
    print(f"Evaluation CSV Saved To   : {csv_path}")
    print("====================================================")


if __name__ == "__main__":
    main()