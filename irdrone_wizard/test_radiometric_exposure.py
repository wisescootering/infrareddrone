
import json
import logging
from pathlib import Path

from radiometric_exposure import load_exposure_data


# Replace this path with the mission folder you want to test.
mission_path = Path(
    r"C:\Air-Mission\FLY-20220125-1202-Blassac"
)
logging.basicConfig(level=logging.WARNING)

exposure_data = load_exposure_data(mission_path)
# Save exposure data
output_dir = (
    mission_path
    / "Radiometric_Calibration"
    / "aruco_calibration_results"
)
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "exposure_data.json"

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(exposure_data, f, indent=2, ensure_ascii=False)

print(f"Exposure data saved: {output_path}")

print(f"\nNumber of shoot points: {len(exposure_data)}")

for number, pair in list(exposure_data.items())[:5]:
    print(f"\nShoot point VIS {number}")
    print("VIS:", pair["VIS"])
    print("NIR:", pair["NIR"])
