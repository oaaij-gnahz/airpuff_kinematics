import numpy as np
from scipy.signal import savgol_filter

from utils.dlc_quality import DLCQualityReport


def _median_filter_1d(data, window_size=5):
    if window_size <= 1:
        return data.copy()
    if window_size % 2 == 0:
        window_size += 1
    pad = window_size // 2
    padded = np.pad(data, ((pad, pad), (0, 0)), mode="edge")
    filtered = np.empty_like(data)
    for i in range(data.shape[0]):
        filtered[i] = np.median(padded[i:i + window_size], axis=0)
    return filtered


def _interpolate_nans(values):
    values = values.astype(np.float64)
    idx = np.arange(values.shape[0])
    valid = np.isfinite(values)
    if np.all(valid):
        return values
    if not np.any(valid):
        return values
    return np.interp(idx, idx[valid], values[valid])


def _longest_true_run(mask):
    mask = np.asarray(mask, dtype=bool)
    if mask.size == 0 or not np.any(mask):
        return 0
    padded = np.pad(mask.astype(np.int8), (1, 1))
    changes = np.diff(padded)
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    return int(np.max(ends - starts))


def preprocess_trial(
    arr,
    likelihood_arr,
    window_size=3,
    anomaly_thresh=20.0,
    jump_scale=20.0,
    min_jump=20.0,
    likelihood_threshold=0.9,
    likelihood_ignore_mask=None,
    return_quality=False,
):
    arr = np.asarray(arr, dtype=np.float64)
    likelihood_arr = np.asarray(likelihood_arr, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] != 2:
        raise ValueError("arr must have shape (N_frames, N_keypoints, 2)")
    if likelihood_arr.shape != arr.shape[:2]:
        raise ValueError("likelihood_arr must have shape (N_frames, N_keypoints)")
    if likelihood_ignore_mask is not None:
        assert arr.shape[1] == len(likelihood_ignore_mask)
        likelihood_arr[:, likelihood_ignore_mask] = 1.0
    n_frames, n_keypoints, _ = arr.shape
    likelihood_mask = (
        ~np.isfinite(likelihood_arr)
        | (likelihood_arr < likelihood_threshold)
    )
    nan_mask = ~np.isfinite(arr[..., 0]) | ~np.isfinite(arr[..., 1])
    # print("nan count:", np.sum(nan_mask))
    # print("Bad likelihood count:", np.sum(likelihood_mask))

    filtered = np.zeros_like(arr)
    filtered[..., 0] = _median_filter_1d(arr[..., 0], window_size)
    filtered[..., 1] = _median_filter_1d(arr[..., 1], window_size)

    residual = np.abs(arr - filtered)
    mad = np.median(residual, axis=0)
    thresh = np.maximum(anomaly_thresh * mad, 1.0)
    finite_residual = np.isfinite(residual).all(axis=-1)
    anomaly_mask = (
        (residual[..., 0] > thresh[..., 0])
        | (residual[..., 1] > thresh[..., 1])
    ) & finite_residual

    jump_mask = np.zeros((n_frames, n_keypoints), dtype=bool)
    # if n_frames > 1:
    #     velocity = np.linalg.norm(np.diff(arr, axis=0), axis=-1)
    #     vel_median = np.nanmedian(velocity, axis=0)
    #     vel_thresh = np.maximum(vel_median * jump_scale, min_jump)
    #     large_jump = velocity > vel_thresh
    #     jump_mask[:-1] |= large_jump
    #     jump_mask[1:] |= large_jump

    bad_mask = nan_mask | likelihood_mask
    # bad_mask = jump_mask | nan_mask | likelihood_mask
    out = filtered.copy()
    out[bad_mask] = np.nan
    # print("bad count", np.sum(bad_mask), "/", bad_mask.size)
    interpolated_mask = np.zeros((n_frames, n_keypoints), dtype=bool)
    for kp in range(n_keypoints):
        for coord in range(2):
            missing_before = ~np.isfinite(out[:, kp, coord])
            out[:, kp, coord] = _interpolate_nans(out[:, kp, coord])
            interpolated_mask[:, kp] |= (
                missing_before & np.isfinite(out[:, kp, coord])
            )
    out = savgol_filter(out, window_length=5, polyorder=3, axis=0)

    report = DLCQualityReport(
        low_likelihood_mask=likelihood_mask,
        nan_mask=nan_mask,
        anomaly_mask=anomaly_mask,
        jump_mask=jump_mask,
        bad_mask=bad_mask,
        interpolated_mask=interpolated_mask,
        low_likelihood_ratio=float(likelihood_mask.mean()),
        bad_ratio=float(likelihood_mask.mean()),
        interpolated_ratio=float(interpolated_mask.mean()),
        bad_fraction_by_keypoint=bad_mask.mean(axis=0),
        low_likelihood_fraction_by_keypoint=likelihood_mask.mean(axis=0),
        interpolated_fraction_by_keypoint=interpolated_mask.mean(axis=0),
        longest_interpolation_gap_by_keypoint=np.array([
            _longest_true_run(interpolated_mask[:, kp])
            for kp in range(n_keypoints)
        ]),
    )
    return (out, report) if return_quality else out
