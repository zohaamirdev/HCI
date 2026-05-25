"""
config/config_manager.py
Saves and loads user settings as JSON.
"""
import json
import os

DEFAULT_CONFIG = {
    "smooth_alpha": 0.35,
    "hand_weight": 0.75,
    "detection_confidence": 0.7,
    "tracking_confidence": 0.5,
    "click_cooldown": 0.6,
    "dwell_enabled": False,
    "dwell_seconds": 1.5,
    "camera_index": 0,
    "gaze_calibration": {
        "min_x": 0.35, "max_x": 0.65,
        "min_y": 0.30, "max_y": 0.70,
    },
    "active_modules": {
        "hand": True,
        "eye": True,
    }
}

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "user_profiles", "default.json")


def load_config(path: str = CONFIG_PATH) -> dict:
    if os.path.exists(path):
        try:
            with open(path, "r") as f:
                data = json.load(f)
            # Merge with defaults so new keys always exist
            merged = {**DEFAULT_CONFIG, **data}
            return merged
        except Exception:
            pass
    return dict(DEFAULT_CONFIG)


def save_config(cfg: dict, path: str = CONFIG_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(cfg, f, indent=2)
