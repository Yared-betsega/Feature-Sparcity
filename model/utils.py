"""
model/utils.py
Shared constants, grade-label helpers, and sklearn evaluation utility.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

# ---------------------------------------------------------------------------
# Grade label constants
# ---------------------------------------------------------------------------

GRADE_ORDER = ["A", "B", "C", "D", "F"]
grade_to_int = {g: i for i, g in enumerate(GRADE_ORDER)}
int_to_grade = {i: g for g, i in grade_to_int.items()}

# ---------------------------------------------------------------------------
# Feature column lists
# ---------------------------------------------------------------------------

NUM_FEATURES = [
    # EUI
    "Site EUI (kBtu/ft²)",
    "Weather Normalized Site EUI (kBtu/ft²)",
    "Source EUI (kBtu/ft²)",
    "Weather Normalized Source EUI (kBtu/ft²)",
    "National Median Site EUI (kBtu/ft²)",
    "National Median Source EUI (kBtu/ft²)",
    # GHG
    "Total (Location-Based) GHG Emissions (Metric Tons CO2e)",
    "Total (Location-Based) GHG Emissions Intensity (kgCO2e/ft²)",
    "Direct GHG Emissions (Metric Tons CO2e)",
    "Direct GHG Emissions Intensity (kgCO2e/ft²)",
    "Indirect (Location-Based) GHG Emissions (Metric Tons CO2e)",
    "Indirect (Location-Based) GHG Emissions Intensity (kgCO2e/ft²)",
    # Energy use
    "Site Energy Use (kBtu)",
    "Weather Normalized Site Energy Use (kBtu)",
    "Source Energy Use (kBtu)",
    "Natural Gas Use (kBtu)",
    "Electricity Use - Grid Purchase (kBtu)",
    "Electricity Use - Grid Purchase and Generated from Onsite Renewable Systems (kBtu)",
    "District Steam Use (kBtu)",
    "Fuel Oil #2 Use (kBtu)",
    "Fuel Oil #4 Use (kBtu)",
    "Percent Electricity",
    # Water
    "Water Use (All Water Sources) (kgal)",
    "Indoor Water Use (All Water Sources) (kgal)",
    "Municipally Supplied Potable Water - Total Use (All Meter Types) (kgal)",
    # Building characteristics
    "Largest Property Use Type - Gross Floor Area (ft²)",
    "Property GFA - Self-Reported (ft²)",
    "Property GFA - Calculated (Buildings) (ft²)",
    "Year Built",
    "Occupancy",
    "Number of Buildings",
    # Annual max demand
    "Annual Maximum Demand (kW)",
    # National median score (population statistic – not the building's own score)
    "National Median ENERGY STAR Score",
]

CAT_FEATURES = [
    "Primary Property Type - Self Selected",
    "Primary Property Type - Portfolio Manager-Calculated",
    "Borough",
    "Construction Status",
    "Metered Areas (Energy)",
    "Metered Areas (Water)",
    "Calendar Year",
]

LOG_TRANSFORM_COLS = [
    "Site EUI (kBtu/ft²)",
    "Weather Normalized Site EUI (kBtu/ft²)",
    "Source EUI (kBtu/ft²)",
    "Weather Normalized Source EUI (kBtu/ft²)",
    "Total (Location-Based) GHG Emissions (Metric Tons CO2e)",
    "Total (Location-Based) GHG Emissions Intensity (kgCO2e/ft²)",
    "Direct GHG Emissions (Metric Tons CO2e)",
    "Direct GHG Emissions Intensity (kgCO2e/ft²)",
    "Indirect (Location-Based) GHG Emissions (Metric Tons CO2e)",
    "Indirect (Location-Based) GHG Emissions Intensity (kgCO2e/ft²)",
    "Site Energy Use (kBtu)",
    "Weather Normalized Site Energy Use (kBtu)",
    "Source Energy Use (kBtu)",
    "Natural Gas Use (kBtu)",
    "Electricity Use - Grid Purchase (kBtu)",
    "Electricity Use - Grid Purchase and Generated from Onsite Renewable Systems (kBtu)",
    "District Steam Use (kBtu)",
    "Fuel Oil #2 Use (kBtu)",
    "Fuel Oil #4 Use (kBtu)",
    "Water Use (All Water Sources) (kgal)",
    "Indoor Water Use (All Water Sources) (kgal)",
    "Municipally Supplied Potable Water - Total Use (All Meter Types) (kgal)",
    "Largest Property Use Type - Gross Floor Area (ft²)",
    "Property GFA - Self-Reported (ft²)",
    "Property GFA - Calculated (Buildings) (ft²)",
    "Annual Maximum Demand (kW)",
]

# Consensus sparse feature set (≥2/3 Lasso / MI / XGBoost votes)
SPARSE_FEATURES = [
    "Borough_MANHATTAN",
    "Direct GHG Emissions Intensity (kgCO2e/ft²)",
    "Indirect (Location-Based) GHG Emissions (Metric Tons CO2e)",
    "Largest Property Use Type - Gross Floor Area (ft²)",
    "Municipally Supplied Potable Water - Total Use (All Meter Types) (kgal)",
    "National Median Site EUI (kBtu/ft²)",
    "National Median Source EUI (kBtu/ft²)",
    "Natural Gas Use (kBtu)",
    "Percent Electricity",
    "Primary Property Type - Portfolio Manager-Calculated_Multifamily Housing",
    "Primary Property Type - Portfolio Manager-Calculated_Non-Refrigerated Warehouse",
    "Primary Property Type - Portfolio Manager-Calculated_Office",
    "Primary Property Type - Self Selected_Multifamily Housing",
    "Primary Property Type - Self Selected_Office",
    "Site EUI (kBtu/ft²)",
    "Source EUI (kBtu/ft²)",
    "Total (Location-Based) GHG Emissions Intensity (kgCO2e/ft²)",
    "Water Use (All Water Sources) (kgal)",
    "Weather Normalized Site EUI (kBtu/ft²)",
    "Weather Normalized Source EUI (kBtu/ft²)",
    "Year Built",
    "missing_Percent Electricity",
]

TARGET = "Grade"

# ---------------------------------------------------------------------------
# sklearn helper
# ---------------------------------------------------------------------------

def eval_sklearn_model(model, X, y):
    """Return accuracy, macro F1, weighted F1 and raw predictions for a fitted sklearn model."""
    preds = model.predict(X)
    return {
        "Accuracy":    round(accuracy_score(y, preds), 4),
        "Macro F1":    round(f1_score(y, preds, average="macro"),    4),
        "Weighted F1": round(f1_score(y, preds, average="weighted"), 4),
        "_preds":      preds,
    }
