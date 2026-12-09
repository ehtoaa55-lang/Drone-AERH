import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def run_simulation(num_points=40, road_length_m=2000, seed=42):
  np.random.seed(seed)
  dist_m = np.linspace(0, road_length_m, num_points)

  # مسار تجريبي قريب من بغداد (يمكن استبداله بإحداثيات طريق عراقي محدد)
  lat = 33.3152 + np.linspace(0, 0.015, num_points)
  lon = 44.3661 + np.linspace(0, 0.012, num_points)

  damage_choices = ["Pothole", "Crack", "Surface damage", "None"]
  probs = [0.22, 0.28, 0.20, 0.30]

  rows = []
  for i in range(num_points):
    dmg = np.random.choice(damage_choices, p=probs)
    area_pct = 0.0 if dmg == "None" else round(np.random.uniform(1.0, 18.0), 1)

    if dmg == "None":
      severity = "None"
    elif dmg == "Pothole" and area_pct >= 8.0:
      severity = "High"
    elif area_pct >= 12.0 or (dmg == "Pothole" and area_pct >= 4.0):
      severity = "Medium"
    else:
      severity = "Low"

    rows.append({
        "Point_ID": i + 1,
        "Distance_m": round(dist_m[i], 1),
        "Lat": round(lat[i], 6),
        "Lon": round(lon[i], 6),
        "Damage_Type": dmg,
        "Area_Pct": area_pct,
        "Severity": severity,
    })

  df = pd.DataFrame(rows)
  damages = df[df["Damage_Type"] != "None"].copy()

  print(f"Total scan points: {len(df)} | Detected damages: {len(damages)}")
  print("\nDamage counts by type:")
  print(damages["Damage_Type"].value_counts())
  print("\nDamage counts by severity:")
  print(damages["Severity"].value_counts())

  colors = {"Low": "gold", "Medium": "orange", "High": "red"}
  plt.figure(figsize=(9, 5))
  plt.plot(
      df["Lon"],
      df["Lat"],
      "--",
      color="gray",
      linewidth=1.5,
      label="Drone Path",
  )

  for sev, col in colors.items():
    sub = damages[damages["Severity"] == sev]
    plt.scatter(
        sub["Lon"],
        sub["Lat"],
        c=col,
        s=85,
        edgecolors="black",
        label=f"Severity: {sev}",
    )

  plt.title("Iraq Road Damage Map (Simulated Drone Survey)")
  plt.xlabel("Longitude")
  plt.ylabel("Latitude")
  plt.legend()
  plt.grid(True, alpha=0.3)
  plt.tight_layout()
  plt.savefig("road_damage_map.png", dpi=150)
  plt.show()

  df.to_csv("road_damage_report.csv", index=False)
  return df


if __name__ == "__main__":
  run_simulation()
