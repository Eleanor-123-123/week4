#!/usr/bin/env python3
"""Week 4 image, geometry, and pose-simulation analysis.

This script deliberately keeps the experiments explicit and reproducible:

* four-panel HLS/response figures for a clear and a shadow image;
* uint8 versus int16 subtraction statistics;
* absolute-L and local-ridge masks;
* an eight-equation DLT homography compared with OpenCV;
* a ten-point collinearity check after the homography;
* a manually seeded vanishing-point fit for the clear road image;
* synthetic camera-pitch/yaw images using H = K R K^-1.

The seeded road-line points are documented in the output summary.  They are
deliberately easy to replace after visually checking the source image.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


DEFAULT_K = np.array(
    [[570.64, 0.0, 329.20], [0.0, 570.02, 251.58], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)
LANE_WIDTH_M = 1.70
BEV_WIDTH_M = 2.400
BEV_LENGTH_M = 7.612
CAMERA_HEIGHT_REFERENCE_M = 0.34


def read_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return image


def put_label(image: np.ndarray, label: str) -> np.ndarray:
    out = image.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(out, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1, cv2.LINE_AA)
    return out


def gray_to_bgr(gray: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.asarray(gray, dtype=np.uint8), cv2.COLOR_GRAY2BGR)


def robust_u8(value: np.ndarray, lo: float | None = None,
              hi: float | None = None) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64)
    if lo is None:
        lo = float(np.percentile(value, 1))
    if hi is None:
        hi = float(np.percentile(value, 99))
    if hi <= lo:
        return np.zeros(value.shape, dtype=np.uint8)
    return np.clip((value - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)


def shift_edge(array: np.ndarray, amount: int) -> tuple[np.ndarray, np.ndarray]:
    left = np.roll(array, amount, axis=1)
    right = np.roll(array, -amount, axis=1)
    left[:, :amount] = array[:, :1]
    right[:, -amount:] = array[:, -1:]
    return left, right


def local_ridge_response(l_channel: np.ndarray, radius: int) -> np.ndarray:
    left, right = shift_edge(l_channel, radius)
    surrounding = np.maximum(left.astype(np.int16), right.astype(np.int16))
    response = l_channel.astype(np.int16) - surrounding
    return np.maximum(response, 0).astype(np.uint16)


def analyse_masks(image: np.ndarray, stem: str, out_dir: Path) -> dict:
    hls = cv2.cvtColor(image, cv2.COLOR_BGR2HLS)
    l_channel = hls[:, :, 1]
    s_channel = hls[:, :, 2]
    road_roi = np.zeros(l_channel.shape, dtype=bool)
    road_roi[int(l_channel.shape[0] * 0.60):, :] = True

    # The 10/30/50 scan is kept visible in the outputs.  A score is only a
    # candidate selector; the report should still mention visual inspection.
    scan = {}
    responses = {}
    for radius in (10, 30, 50):
        response = local_ridge_response(l_channel, radius)
        responses[radius] = response
        mask = response >= 30
        roi_response = response[road_roi]
        roi_mask = mask[road_roi]
        scan[str(radius)] = {
            "radius_px": radius,
            "threshold": 30,
            "positive_pixels_total": int(mask.sum()),
            "positive_pixels_road_roi": int(roi_mask.sum()),
            "road_roi_positive_ratio": float(roi_mask.mean()),
            "road_roi_p95_response": float(np.percentile(roi_response, 95)),
            "road_roi_max_response": int(roi_response.max()),
        }
        cv2.imwrite(str(out_dir / f"{stem}_response_r{radius}.png"),
                    put_label(gray_to_bgr(robust_u8(response)),
                              f"local ridge response r={radius}px"))

    # Visual inspection of the three generated scans on these images shows
    # that 30 px keeps both white lane boundaries more completely than 10 px,
    # while 50 px starts to include broader road/background structures.
    # Keep all three scans in the output so the report can show the choice.
    selected_radius = 30
    selected_response = responses[selected_radius]
    absolute_mask = (l_channel > 200).astype(np.uint8) * 255
    ridge_mask = (selected_response >= 30).astype(np.uint8) * 255

    # Explicitly demonstrate uint8 underflow versus signed subtraction.
    left, right = shift_edge(l_channel, selected_radius)
    neighbour = np.maximum(left, right)
    u8_response = (l_channel - neighbour).astype(np.uint8)
    i16_response = l_channel.astype(np.int16) - neighbour.astype(np.int16)
    u8_positive = u8_response > 0
    i16_positive = i16_response > 0

    panels = [
        put_label(image, "original BGR"),
        put_label(cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                  "channel-swapped display"),
        put_label(gray_to_bgr(l_channel), "HLS L channel"),
        put_label(gray_to_bgr(robust_u8(selected_response)),
                  f"local ridge response r={selected_radius}px"),
    ]
    top = np.hstack(panels[:2])
    bottom = np.hstack(panels[2:])
    cv2.imwrite(str(out_dir / f"{stem}_four_panel.png"), np.vstack([top, bottom]))

    cv2.imwrite(str(out_dir / f"{stem}_absolute_L_gt200.png"),
                put_label(gray_to_bgr(absolute_mask), "absolute mask L > 200"))
    cv2.imwrite(str(out_dir / f"{stem}_ridge_mask.png"),
                put_label(gray_to_bgr(ridge_mask),
                          f"ridge mask response >= 30, r={selected_radius}px"))
    cv2.imwrite(str(out_dir / f"{stem}_uint8_subtraction.png"),
                put_label(gray_to_bgr(robust_u8(u8_response)),
                          "uint8 subtraction (wraparound)"))
    cv2.imwrite(str(out_dir / f"{stem}_int16_subtraction.png"),
                put_label(gray_to_bgr(robust_u8(i16_response)),
                          "int16 subtraction (signed)"))

    return {
        "image": stem,
        "shape": list(image.shape),
        "dtype": str(image.dtype),
        "channels": {
            "L_mean": float(l_channel.mean()),
            "L_p95": float(np.percentile(l_channel, 95)),
            "S_mean": float(s_channel.mean()),
        },
        "absolute_L_gt200_pixels": int((l_channel > 200).sum()),
        "ridge_mask_pixels": int((selected_response >= 30).sum()),
        "ridge_radius_selected_px": selected_radius,
        "ridge_scan": scan,
        "uint8_subtraction": {
            "positive_pixels": int(u8_positive.sum()),
            "max": int(u8_response.max()),
            "underflow_wrapped_pixels": int(
                ((u8_response > 200) & (i16_response < 0)).sum()),
        },
        "int16_subtraction": {
            "positive_pixels": int(i16_positive.sum()),
            "negative_pixels": int((i16_response < 0).sum()),
            "min": int(i16_response.min()),
            "max": int(i16_response.max()),
        },
    }


def dlt_homography(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    rows = []
    for (x, y), (u, v) in zip(source, target):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, vh = np.linalg.svd(np.asarray(rows, dtype=np.float64))
    h = vh[-1].reshape(3, 3)
    return h / h[2, 2]


def project(points: np.ndarray, h: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    homogeneous = np.column_stack([points, np.ones(len(points))])
    mapped = homogeneous @ h.T
    return mapped[:, :2] / mapped[:, 2:3]


def line_from_points(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    x1, y1 = p1
    x2, y2 = p2
    return np.cross([x1, y1, 1.0], [x2, y2, 1.0])


def line_intersection(line_a: np.ndarray, line_b: np.ndarray) -> np.ndarray:
    point = np.cross(line_a, line_b)
    return point[:2] / point[2]


def fit_vanishing_point() -> tuple[np.ndarray, dict]:
    # Seeded from the visible outer edges of the blue lane in road_clear.png.
    # These points are intentionally kept in one place for easy adjustment.
    left_segment = np.array([[5.0, 470.0], [280.0, 372.0]])
    right_segment = np.array([[635.0, 470.0], [350.0, 372.0]])
    left_line = line_from_points(*left_segment)
    right_line = line_from_points(*right_segment)
    vp = line_intersection(left_line, right_line)
    return vp, {
        "left_segment": left_segment.tolist(),
        "right_segment": right_segment.tolist(),
        "left_line": left_line.tolist(),
        "right_line": right_line.tolist(),
        "vanishing_point": vp.tolist(),
    }


def draw_vp(image: np.ndarray, vp: np.ndarray, segments: dict,
            label: str) -> np.ndarray:
    out = image.copy()
    for key, colour in (("left_segment", (0, 255, 0)),
                        ("right_segment", (0, 0, 255))):
        pts = np.asarray(segments[key], dtype=np.int32)
        cv2.line(out, tuple(pts[0]), tuple(pts[1]), colour, 2)
    x, y = np.round(vp).astype(int)
    cv2.drawMarker(out, (x, y), (255, 0, 255), cv2.MARKER_CROSS, 24, 2)
    cv2.putText(out, f"{label} VP=({x},{y})", (8, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2,
                cv2.LINE_AA)
    return out


def rotation_x(degrees: float) -> np.ndarray:
    a = math.radians(degrees)
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def rotation_y(degrees: float) -> np.ndarray:
    a = math.radians(degrees)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def simulate_pose(image: np.ndarray, k: np.ndarray, rotation: np.ndarray,
                  output: Path) -> np.ndarray:
    h, w = image.shape[:2]
    homography = k @ rotation @ np.linalg.inv(k)
    simulated = cv2.warpPerspective(
        image, homography, (w, h), flags=cv2.INTER_LINEAR,
        # Pixels outside the transformed field of view are intentionally left
        # black.  Reflecting the border would create artificial road markings.
        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    cv2.imwrite(str(output), simulated)
    return homography


def run_geometry(image: np.ndarray, out_dir: Path, k: np.ndarray) -> dict:
    h, w = image.shape[:2]
    # Make the destination lane width consistent with the supplied metric
    # values: 1.70 m occupies 1.70/2.400 of a 2.400 m-wide, 640 px BEV.
    lane_width_px = w * LANE_WIDTH_M / BEV_WIDTH_M
    lane_left_x = 0.5 * (w - lane_width_px)
    lane_right_x = 0.5 * (w + lane_width_px)
    source = np.array([[280, 372], [350, 372], [635, 470], [5, 470]],
                      dtype=np.float64)
    target = np.array([[lane_left_x, 0], [lane_right_x, 0],
                       [lane_right_x, h - 1], [lane_left_x, h - 1]],
                      dtype=np.float64)
    h_dlt = dlt_homography(source, target)
    h_cv = cv2.getPerspectiveTransform(source.astype(np.float32),
                                       target.astype(np.float32)).astype(np.float64)
    projected_dlt = project(source, h_dlt)
    projected_cv = project(source, h_cv)
    reprojection_residual_px = np.linalg.norm(projected_dlt - target, axis=1)
    dlt_cv_difference = np.linalg.norm(projected_dlt - projected_cv, axis=1)

    warped = cv2.warpPerspective(image, h_dlt, (w, h))
    cv2.imwrite(str(out_dir / "road_clear_dlt_warp.png"), warped)
    overlay = image.copy()
    cv2.polylines(overlay, [source.astype(np.int32)], True, (0, 255, 255), 2)
    cv2.imwrite(str(out_dir / "road_clear_dlt_source_quad.png"), overlay)

    # Ten points on the top source edge, then measure their distance to the
    # best-fit line after mapping.
    t = np.linspace(0.0, 1.0, 10)[:, None]
    ten_source = source[0] * (1 - t) + source[1] * t
    ten_target = project(ten_source, h_dlt)
    fitted = cv2.fitLine(ten_target.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01)
    vx, vy, x0, y0 = [float(v) for v in fitted.reshape(-1)]
    distances = np.abs(vy * (ten_target[:, 0] - x0) -
                      vx * (ten_target[:, 1] - y0))

    vp, vp_info = fit_vanishing_point()
    cv2.imwrite(str(out_dir / "road_clear_vanishing_point.png"),
                draw_vp(image, vp, vp_info, "clear road"))

    # Predict the transformed vanishing point for synthetic pose changes.
    pose_results = {}
    for name, degrees, rotation in (
        ("pitch_up_sim", 4.0, rotation_x(4.0)),
        ("yaw_left_sim", 3.0, rotation_y(3.0)),
    ):
        pose_h = k @ rotation @ np.linalg.inv(k)
        simulated_vp = project(vp[None, :], pose_h)[0]
        pose_results[name] = {
            "angle_deg": degrees,
            "vanishing_point_before": vp.tolist(),
            "vanishing_point_after_predicted": simulated_vp.tolist(),
            "delta_xy": (simulated_vp - vp).tolist(),
        }

    return {
        "source_points": source.tolist(),
        "target_points": target.tolist(),
        "dlt_matrix": h_dlt.tolist(),
        "opencv_matrix": h_cv.tolist(),
        "dlt_reprojection_residual_px": reprojection_residual_px.tolist(),
        "dlt_reprojection_max_px": float(reprojection_residual_px.max()),
        "dlt_vs_opencv_projected_point_difference_px": dlt_cv_difference.tolist(),
        "ten_point_collinearity_residual_px": distances.tolist(),
        "ten_point_collinearity_max_px": float(distances.max()),
        "metric_scale": {
            "lane_width_m": LANE_WIDTH_M,
            "bev_width_m": BEV_WIDTH_M,
            "bev_length_m": BEV_LENGTH_M,
            "camera_height_reference_m": CAMERA_HEIGHT_REFERENCE_M,
            "x_per_pix_m": BEV_WIDTH_M / w,
            "y_per_pix_m": BEV_LENGTH_M / h,
            "lane_width_expected_px_in_bev": lane_width_px,
            "five_percent_width_error_m": 0.05 * LANE_WIDTH_M,
            "acceptable_reconstructed_width_m": [
                LANE_WIDTH_M * 0.95, LANE_WIDTH_M * 1.05],
        },
        "vanishing_point": vp_info,
        "camera_matrix_used_for_simulation": k.tolist(),
        "pose_simulations": pose_results,
    }


def write_summary(out_dir: Path, clear_stats: dict, shadow_stats: dict,
                  geometry: dict) -> None:
    def fmt(value: float) -> str:
        return f"{value:.4f}"

    summary = [
        "# Week 4 preliminary analysis",
        "",
        "## Input images",
        f"- road_clear: `{clear_stats['shape']}`, dtype `{clear_stats['dtype']}`",
        f"- road_shadow_or_glare2: `{shadow_stats['shape']}`, dtype `{shadow_stats['dtype']}`",
        "- The second image is treated as a shadow/dark scene, not as a confirmed glare scene.",
        "",
        "## Mask and illumination results",
    ]
    for stats in (clear_stats, shadow_stats):
        summary.extend([
            f"### {stats['image']}",
            f"- absolute `L > 200` pixels: `{stats['absolute_L_gt200_pixels']}`",
            f"- local-ridge pixels at response >= 30: `{stats['ridge_mask_pixels']}`",
            f"- selected response radius: `{stats['ridge_radius_selected_px']} px` (chosen after visual comparison of the 10/30/50 scan figures)",
            f"- uint8 positive pixels: `{stats['uint8_subtraction']['positive_pixels']}`, int16 positive pixels: `{stats['int16_subtraction']['positive_pixels']}`",
            f"- int16 negative pixels: `{stats['int16_subtraction']['negative_pixels']}`, uint8 wrapped pixels: `{stats['uint8_subtraction']['underflow_wrapped_pixels']}`",
            "",
        ])
    summary.extend([
        "## DLT and line checks",
        f"- DLT max four-point reprojection residual: `{fmt(geometry['dlt_reprojection_max_px'])} px`",
        f"- max difference between DLT and OpenCV projected points: `{fmt(max(geometry['dlt_vs_opencv_projected_point_difference_px']))} px`",
        f"- ten-point mapped-edge max collinearity residual: `{fmt(geometry['ten_point_collinearity_max_px'])} px`",
        "",
        "## Metric scale values supplied for this vehicle camera",
        f"- lane width: `{geometry['metric_scale']['lane_width_m']:.3f} m`",
        f"- BEV width / length: `{geometry['metric_scale']['bev_width_m']:.3f} m` / `{geometry['metric_scale']['bev_length_m']:.3f} m`",
        f"- x_per_pix: `{geometry['metric_scale']['x_per_pix_m']:.6f} m/px`",
        f"- y_per_pix: `{geometry['metric_scale']['y_per_pix_m']:.6f} m/px`",
        f"- expected lane width in the 640 px BEV: `{geometry['metric_scale']['lane_width_expected_px_in_bev']:.2f} px`",
        f"- 5% reconstructed-width interval: `{geometry['metric_scale']['acceptable_reconstructed_width_m'][0]:.3f}–{geometry['metric_scale']['acceptable_reconstructed_width_m'][1]:.3f} m`",
        "- camera height `0.34 m` is kept as a reference value until it is confirmed by a tape measurement.",
        "",
        "## Vanishing point and pose simulation",
        f"- seeded clear-road vanishing point: `{geometry['vanishing_point']['vanishing_point']}`",
        "- `pitch_up_sim` and `yaw_left_sim` are synthetic H=K R K^-1 experiments, not real camera movement.",
        "- The supplied intrinsic matrix is used only because the reference package provides it for the 640x480 vehicle camera; replace it if the images came from another camera.",
        "",
        "## Remaining evidence needed",
        "- actual tape-measured lane width for the <5% scale check;",
        "- actual camera height if metric ground-plane distance is required;",
        "- a clearly documented synthetic angle or a real before/after pose pair for the final pose table;",
        "- visual confirmation of the 10/30/50 response scan before naming the selected working point in the final report.",
    ])
    (out_dir / "preliminary_analysis.md").write_text("\n".join(summary) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clear", type=Path, required=True)
    parser.add_argument("--shadow", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    clear = read_image(args.clear)
    shadow = read_image(args.shadow)

    clear_stats = analyse_masks(clear, "road_clear", args.out_dir)
    shadow_stats = analyse_masks(shadow, "road_shadow", args.out_dir)

    # Generate explicit pose simulations from the clear image.
    pitch_h = simulate_pose(clear, DEFAULT_K, rotation_x(4.0),
                            args.out_dir / "pose_after_pitch_sim.png")
    yaw_h = simulate_pose(clear, DEFAULT_K, rotation_y(3.0),
                          args.out_dir / "pose_after_yaw_sim.png")
    pose_panel = np.hstack([
        put_label(clear, "before"),
        put_label(read_image(args.out_dir / "pose_after_pitch_sim.png"),
                  "simulated pitch +4 deg"),
        put_label(read_image(args.out_dir / "pose_after_yaw_sim.png"),
                  "simulated yaw +3 deg"),
    ])
    cv2.imwrite(str(args.out_dir / "pose_simulation_comparison.png"), pose_panel)

    geometry = run_geometry(clear, args.out_dir, DEFAULT_K)
    geometry["pose_simulations"]["pitch_up_sim"]["homography"] = pitch_h.tolist()
    geometry["pose_simulations"]["yaw_left_sim"]["homography"] = yaw_h.tolist()

    result = {"clear": clear_stats, "shadow": shadow_stats, "geometry": geometry}
    (args.out_dir / "analysis_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    write_summary(args.out_dir, clear_stats, shadow_stats, geometry)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
