from dataclasses import dataclass
from importlib import import_module
from typing import Any

import numpy as np


@dataclass
class DLCQualityReport:
    low_likelihood_mask: np.ndarray
    nan_mask: np.ndarray
    anomaly_mask: np.ndarray
    jump_mask: np.ndarray
    bad_mask: np.ndarray
    interpolated_mask: np.ndarray
    low_likelihood_ratio: float
    bad_ratio: float
    interpolated_ratio: float
    bad_fraction_by_keypoint: np.ndarray
    low_likelihood_fraction_by_keypoint: np.ndarray
    interpolated_fraction_by_keypoint: np.ndarray
    longest_interpolation_gap_by_keypoint: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        return {
            "low_likelihood_mask": self.low_likelihood_mask,
            "nan_mask": self.nan_mask,
            "anomaly_mask": self.anomaly_mask,
            "jump_mask": self.jump_mask,
            "bad_mask": self.bad_mask,
            "interpolated_mask": self.interpolated_mask,
            "low_likelihood_ratio": self.low_likelihood_ratio,
            "bad_ratio": self.bad_ratio,
            "interpolated_ratio": self.interpolated_ratio,
            "bad_fraction_by_keypoint": self.bad_fraction_by_keypoint,
            "low_likelihood_fraction_by_keypoint": (
                self.low_likelihood_fraction_by_keypoint
            ),
            "interpolated_fraction_by_keypoint": (
                self.interpolated_fraction_by_keypoint
            ),
            "longest_interpolation_gap_by_keypoint": (
                self.longest_interpolation_gap_by_keypoint
            ),
        }


def get_dlc_quality_module(method: str):
    """Load one of the supported DLC quality-control implementations."""
    module_names = {
        "original": "utils.dlc_quality_original",
        "tooMuchVibe": "utils.dlc_quality_tooMuchVibe",
    }
    if method not in module_names:
        supported = ", ".join(sorted(module_names))
        raise ValueError(
            f"Unknown DLC preprocessing method {method!r}; "
            f"choose one of: {supported}"
        )
    return import_module(module_names[method])


def quality_dict_to_rowdata(
        quality: dict,
        trial_idstr : str,
        method_name : str,
        bodyparts : list
        ):
    longest_gap = quality["longest_interpolation_gap_by_keypoint"]
    quality_row = {
        "trial": trial_idstr,
        "dlc_method": method_name,
        "low_likelihood_ratio": quality["low_likelihood_ratio"],
        "bad_ratio": quality["bad_ratio"],
        "interpolated_ratio": quality["interpolated_ratio"],
        "longest_interpolation_gap": int(np.max(longest_gap)),
        "keypoint_with_longest_interpolation_gap": (
            bodyparts[int(np.argmax(longest_gap))]
        ),
        "bad_fraction_max_by_keypoint": float(
            np.max(quality["bad_fraction_by_keypoint"])
        ),
    }
    for i_bp, bodypart in enumerate(bodyparts):
        quality_row[f"{bodypart}_bad_fraction"] = float(
            quality["bad_fraction_by_keypoint"][i_bp]
        )
        quality_row[f"{bodypart}_low_likelihood_fraction"] = float(
            quality["low_likelihood_fraction_by_keypoint"][i_bp]
        )
        quality_row[f"{bodypart}_interpolated_fraction"] = float(
            quality["interpolated_fraction_by_keypoint"][i_bp]
        )
        quality_row[f"{bodypart}_longest_interpolation_gap"] = int(
            longest_gap[i_bp]
        )
    return quality_row