"""Lightweight smoke checks for feature validation and the frontend/API contract."""
from insurance.schema import FEATURES, validate_inputs

sample = {
    "Exposure": 1.0, "VehPower": 6, "VehAge": 5, "DrivAge": 40,
    "BonusMalus": 50, "Density": 1000, "Area": "D", "VehBrand": "B2",
    "VehGas": "Regular", "Region": "R11"
}
clean = validate_inputs(sample)
assert list(clean) == FEATURES
try:
    validate_inputs({**sample, "DrivAge": 10})
except ValueError:
    pass
else:
    raise AssertionError("Invalid driver age was not rejected")
print("ClaimLens schema smoke tests passed")
