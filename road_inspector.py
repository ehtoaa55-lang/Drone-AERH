 import os
import json
import cv2
import numpy as np


def inspect_road_frame(frame, min_area=350):
    """يكتشف الحفر والتشققات وتلف السطح في صورة أو إطار فيديو حقيقي."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)

    # كشف المناطق الداكنة (حفر/تلف) والحواف الحادة (تشققات)
    _, dark_mask = cv2.threshold(blurred, 55, 255, cv2.THRESH_BINARY_INV)
    edges = cv2.Canny(blurred, 60, 160)
    combined = cv2.bitwise_or(dark_mask, edges)

    kernel = np.ones((5, 5), np.uint8)
    cleaned = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    annotated = frame.copy()
    detections = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        aspect_ratio = w / float(h + 1e-5)

        if aspect_ratio > 2.6 or aspect_ratio < 0.38:
            label = "Crack"
            color = (0, 165, 255)
        elif area > 2200:
            label = "Pothole"
            color = (0, 0, 255)
        else:
            label = "Surface Damage"
            color = (0, 215, 255)

        severity = "High" if area > 2000 else ("Medium" if area > 900 else "Low")
        detections.append({
            "type": label,
            "severity": severity,
            "area_px": int(area),
            "bbox": [int(x), int(y), int(w), int(h)]
        })

        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            annotated,
            f"{label} ({severity})",
            (x, max(20, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2
        )

    return annotated, detections


def process_media(input_path, output_dir="inspection_output", frame_step=15):
    os.makedirs(output_dir, exist_ok=True)
    ext = os.path.splitext(input_path)[1].lower()
    report = {"source": input_path, "findings": []}

    if ext in [".jpg", ".jpeg", ".png", ".webp"]:
        img = cv2.imread(input_path)
        if img is None:
            raise FileNotFoundError(f"تعذر قراءة الصورة: {input_path}")

        annotated, dets = inspect_road_frame(img)
        out_img = os.path.join(output_dir, "annotated_" + os.path.basename(input_path))
        cv2.imwrite(out_img, annotated)
        report["findings"] = dets
        report["output_image"] = out_img

    elif ext in [".mp4", ".avi", ".mov", ".mkv"]:
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"تعذر فتح الفيديو: {input_path}")

        idx = 0
        saved_frames = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if idx % frame_step == 0:
                annotated, dets = inspect_road_frame(frame)
                if dets:
                    out_frame = os.path.join(output_dir, f"frame_{idx}.jpg")
                    cv2.imwrite(out_frame, annotated)
                    report["findings"].append({
                        "frame": idx,
                        "output_frame": out_frame,
                        "detections": dets
                    })
                    saved_frames += 1
            idx += 1
        cap.release()
        report["frames_with_defects"] = saved_frames
    else:
        raise ValueError("صيغة الملف غير مدعومة. استخدم صورة أو فيديو.")

    report_path = os.path.join(output_dir, "report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    return report


if __name__ == "__main__":
    # ضع مسار صورة حقيقية أو فيديو حقيقي لطريق هنا ثم شغّل الملف
    sample_media = "sample_road.jpg"
    if os.path.exists(sample_media):
        result = process_media(sample_media)
        print("تم الفحص بنجاح. التقرير:", json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print("ضع صورة أو فيديو باسم sample_road.jpg (أو عدّل sample_media) لتشغيل الفحص الحقيقي.")
