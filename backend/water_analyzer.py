import pandas as pd

# Baseline thresholds: (min_normal, max_normal, min_warning, max_warning)
THRESHOLDS = {
    "ph": {
        "unit": "",
        "normal": (7.5, 8.5),
        "warning": (7.0, 9.0),
        "label": "pH",
    },
    "salinity": {
        "unit": "ppt",
        "normal": (10.0, 30.0),
        "warning": (5.0, 35.0),
        "label": "Salinity",
    },
    "hardness": {
        "unit": "mg/L",
        "normal": (100.0, 300.0),
        "warning": (50.0, 400.0),
        "label": "Hardness",
    },
    "ammonia": {  # Assumes unionized ammonia (NH3-N)
        "unit": "mg/L",
        "normal": (0.0, 0.05),
        "warning": (0.0, 0.1),
        "label": "Ammonia",
    },
    "nitrite": {
        "unit": "mg/L",
        "normal": (0.0, 0.1),
        "warning": (0.0, 0.5),
        "label": "Nitrite",
    },
    "dissolved_oxygen": {
        "unit": "mg/L",
        "normal": (5.0, 12.0),
        "warning": (3.0, 14.0),
        "label": "Dissolved Oxygen",
    },
}

STATUS_SCORE = {"Normal": 100, "Warning": 60, "Critical": 20}


def _classify(value: float, normal: tuple, warning: tuple) -> str:
    n_low, n_high = normal
    w_low, w_high = warning
    if n_low <= value <= n_high:
        return "Normal"
    if w_low <= value <= w_high:
        return "Warning"
    return "Critical"


def analyze_water(params: dict) -> dict:
    rows = []
    for key, cfg in THRESHOLDS.items():
        if key not in params:
            continue
        val = float(params[key])
        status = _classify(val, cfg["normal"], cfg["warning"])
        rows.append(
            {
                "parameter": key,
                "label": cfg["label"],
                "value": val,
                "unit": cfg["unit"],
                "status": status,
                "safe_range": f"{cfg['normal'][0]}–{cfg['normal'][1]} {cfg['unit']}".strip(),
                "score": STATUS_SCORE[status],
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        return {"overall_score": 0, "overall_status": "Unknown", "parameters": [], "alerts": []}

    overall_score = round(float(df["score"].mean()), 1)
    if "Critical" in df["status"].values:
        overall_status = "Critical"
    elif "Warning" in df["status"].values:
        overall_status = "Warning"
    else:
        overall_status = "Normal"

    alerts = [
        f"{r['label']} is {r['status']} ({r['value']} {r['unit']}, safe: {r['safe_range']})"
        for _, r in df[df["status"] != "Normal"].iterrows()
    ]

    return {
        "overall_score": overall_score,
        "overall_status": overall_status,
        "parameters": df.drop(columns=["score"]).to_dict(orient="records"),
        "alerts": alerts,
    }


if __name__ == "__main__":
    sample = {
        "ph": 8.1,
        "salinity": 20.0,
        "hardness": 180.0,
        "ammonia": 0.12,
        "nitrite": 0.08,
        "dissolved_oxygen": 4.2,
    }
    print(analyze_water(sample))