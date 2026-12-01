import io
import pandas as pd

FEATURES = ["Exposure", "VehPower", "VehAge", "DrivAge", "BonusMalus", "Density", "Area", "VehBrand", "VehGas", "Region"]
NUMERIC = {
    "Exposure": [0.0, 1.0, False], "VehPower": [4, 15, True], "VehAge": [0, 100, True],
    "DrivAge": [18, 100, True], "BonusMalus": [50, 350, True], "Density": [1, 30000, True]
}
CATEGORICAL = {
    "Area": ["A", "B", "C", "D", "E", "F"],
    "VehBrand": [f"B{i}" for i in range(1, 15)],
    "VehGas": ["Diesel", "Regular"],
    "Region": ["R11", "R21", "R22", "R23", "R24", "R25", "R26", "R31", "R41", "R42", "R43", "R52", "R53", "R54", "R72", "R73", "R74", "R82", "R83", "R91", "R93", "R94"]
}
LABELS = {
    "Exposure": "Policy exposure (years)", "VehPower": "Vehicle power", "VehAge": "Vehicle age (years)",
    "DrivAge": "Driver age (years)", "BonusMalus": "Bonus-malus score", "Density": "Area population density",
    "Area": "Area code", "VehBrand": "Vehicle brand", "VehGas": "Fuel type", "Region": "Region code"
}
DISCLAIMER = "Educational estimate only. This model predicts historical claim occurrence; it does not predict fraud, claim approval or claim amount. Do not use for real insurance decisions."

def validate_inputs(data):
    clean = {}
    for name in FEATURES:
        if name not in data:
            raise ValueError(f"Missing field: {name}")
        if name in NUMERIC:
            try: value = float(data[name])
            except (TypeError, ValueError): raise ValueError(f"{LABELS[name]} must be numeric.")
            lo, hi, integer = NUMERIC[name]
            if value < lo or value > hi: raise ValueError(f"{LABELS[name]} must be between {lo} and {hi}.")
            if integer and not value.is_integer(): raise ValueError(f"{LABELS[name]} must be a whole number.")
            clean[name] = int(value) if integer else value
        else:
            value = str(data[name])
            if value not in CATEGORICAL[name]: raise ValueError(f"Invalid {LABELS[name]} value.")
            clean[name] = value
    return clean

def read_input_csv(raw):
    try: frame = pd.read_csv(io.BytesIO(raw))
    except Exception as exc: raise ValueError(f"Could not read CSV: {exc}")
    if len(frame) > 10000: raise ValueError("CSV cannot contain more than 10,000 rows.")
    missing = [x for x in FEATURES if x not in frame.columns]
    if missing: raise ValueError("Missing required columns: " + ", ".join(missing))
    return frame[FEATURES]
