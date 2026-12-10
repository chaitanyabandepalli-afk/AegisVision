
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
pilot_dir = ROOT / "data" / "raw" / "tigas" / "pilot"

files = [p for p in pilot_dir.iterdir() if p.is_file()]

if not files:
    print("No pilot files found.")
    raise SystemExit

total_bytes = sum(p.stat().st_size for p in files)
average_bytes = total_bytes / len(files)

estimated_5000 = average_bytes * 5000
estimated_gb = estimated_5000 / (1024 ** 3)

print("Pilot image count:", len(files))
print("Pilot total size (MB):", round(total_bytes / (1024 ** 2), 2))
print("Average image size (KB):", round(average_bytes / 1024, 2))
print("Estimated 5000 image storage (GB):", round(estimated_gb, 2))
