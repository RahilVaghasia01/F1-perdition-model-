from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
FASTF1_CACHE_DIR = ROOT / "data" / "cache"
FASTF1_CACHE = FASTF1_CACHE_DIR  # keep old name working
MANIFEST = ROOT / "data" / "manifest.parquet"
PROCESSED = ROOT / "data" / "processed"
SERVED = ROOT / "app_data"

SESSIONS = ["FP1", "FP2", "FP3", "Q", "R", "S", "SQ"]