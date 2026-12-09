import cv2
import numpy as np
import pandas as pd


def classify_severity(damage_type: str, area_pct: float) -> str:
  if damage_type == "Pothole" and area_pct >= 8.0:
    return "High"
  if area_pct >= 12.0 or (damage_type == "Pothole" and area_pct >= 4.0):
    return "Medium"
  return "Low"


def detect_road_damages(
    image_path: str,
    output_image_path: str = "detected_road.jpg",
    output_csv_path: str = "road_damage_detections.csv",
):
  img = cv2.imread(image_path)
  if img is None:
    raise FileNotFoundError(f"لم يتم العثور على الصورة: {image_path}")

  h, w, _ = img.shape
  total_area = float(h * w)

  # التركيز على الجزء السفلي/الأوسط من الصورة حيث يظهر سطح الطريق بوضوح
  gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
  blur = cv2.GaussianBlur(gray, (7, 7), 0)

  # 1. رصد المناطق الداكنة (مؤشر محتمل للحفر العميقة Potholes)
  _, dark_mask = cv2.threshold(blur, 55, 255, cv2.THRESH_BINARY_INV)
  kernel = np.ones((7, 7), np.uint8)
  dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_CLOSE, kernel)

  # 2. رصد الحواف والشقوق (مؤشر للتشققات Cracks)
  edges = cv2.Canny(blur, 60, 160)
  edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)

  detections = []
  annotated = img.copy()

  # استخراج مناطق الحفر
  contours_pothole, _ = cv2.findContours(
      dark_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
  )
  for cnt in contours_pothole:
    area = cv2.contourArea(cnt)
    if area < 450:
      continue
    x, y, bw, bh = cv2.boundingRect(cnt)
    area_pct = round((area / total_area) * 100.0, 2)
    severity = classify_severity("Pothole", area_pct)
    detections.append({
        "ID": len(detections) + 1,
        "Damage_Type": "Pothole",
        "Area_Pct": area_pct,
        "Severity": severity,
        "X": x,
        "Y": y,
        "W": bw,
        "H": bh,
    })

  # استخراج مناطق التشققات
  contours_crack, _ = cv2.findContours(
      edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
  )
  for cnt in contours_crack:
    area = cv2.contourArea(cnt)
    x, y, bw, bh = cv2.boundingRect(cnt)
    aspect_ratio = max(bw, bh) / max(1, min(bw, bh))
    if area > 180 and aspect_ratio >= 3.0:
      area_pct = round(((bw * bh) / total_area) * 100.0, 2)
      severity = classify_severity("Crack", area_pct)
      detections.append({
          "ID": len(detections) + 1,
          "Damage_Type": "Crack",
          "Area_Pct": area_pct,
          "Severity": severity,
          "X": x,
          "Y": y,
          "W": bw,
          "H": bh,
      })

  # رسم الإطارات والتسميات على الصورة الناتجة
  color_map = {
      "Low": (0, 215, 255),  # أصفر ذهبي (BGR)
      "Medium": (0, 140, 255),  # برتقالي (BGR)
      "High": (0, 0, 255),  # أحمر (BGR)
  }

  for det in detections:
    col = color_map.get(det["Severity"], (255, 255, 0))
    x, y, bw, bh = det["X"], det["Y"], det["W"], det["H"]
    cv2.rectangle(annotated, (x, y), (x + bw, y + bh), col, 2)
    label = f"{det['Damage_Type']} [{det['Severity']}]"
    cv2.putText(
        annotated,
        label,
        (x, max(18, y - 6)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        col,
        2,
    )

  cv2.imwrite(output_image_path, annotated)
  df = pd.DataFrame(detections)
  df.to_csv(output_csv_path, index=False)

  print(f"تم حفظ الصورة الموسومة في: {output_image_path}")
  print(f"تم حفظ تقرير النتائج في: {output_csv_path}")
  print(f"إجمالي الحالات المرصودة: {len(df)}")
  return df


if __name__ == "__main__":
  # غيّر اسم الصورة إلى صورة طريق حقيقية عند التشغيل
  # detect_road_damages("iraq_road_sample.jpg")
  print(
      "ai_detector.py جاهز. مرّر مسار صورة طريق حقيقية إلى"
      " detect_road_damages('image.jpg')."
  )
