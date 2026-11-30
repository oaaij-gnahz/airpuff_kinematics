import numpy as np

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
        window = padded[i:i + window_size]
        for channel in range(window.shape[1]):
            valid = window[:, channel][np.isfinite(window[:, channel])]
            filtered[i, channel] = np.median(valid) if valid.size else np.nan
    return filtered


def _interpolate_nans(values, max_gap_frames=None):
    values = values.astype(np.float64)
    idx = np.arange(values.shape[0])
    valid = np.isfinite(values)
    if np.all(valid):
        return values
    if not np.any(valid):
        return values
    interp_values = values.copy()
    invalid = ~valid
    start = 0
    while start < values.shape[0]:
        if not invalid[start]:
            start += 1
            continue
        end = start
        while end < values.shape[0] and invalid[end]:
            end += 1
        gap_length = end - start
        if (
            start > 0
            and end < values.shape[0]
            and (max_gap_frames is None or gap_length <= max_gap_frames)
        ):
            interp_values[start:end] = np.interp(
                idx[start:end],
                np.array([start - 1, end]),
                np.array([values[start - 1], values[end]]),
            )
        start = end
    return interp_values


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
    anomaly_thresh=7.0,
    jump_scale=7.0,
    min_jump=20.0,
    likelihood_threshold=0.9,
    max_interpolation_gap=10,
    return_quality=False,
):
    arr = np.asarray(arr, dtype=np.float64)
    likelihood_arr = np.asarray(likelihood_arr, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] != 2:
        raise ValueError("arr must have shape (N_frames, N_keypoints, 2)")
    if likelihood_arr.shape != arr.shape[:2]:
        raise ValueError("likelihood_arr must have shape (N_frames, N_keypoints)")

    n_frames, n_keypoints, _ = arr.shape
    likelihood_mask = (
        ~np.isfinite(likelihood_arr)
        | (likelihood_arr < likelihood_threshold)
    )
    nan_mask = ~np.isfinite(arr[..., 0]) | ~np.isfinite(arr[..., 1])

    valid_arr = arr.copy()
    valid_arr[likelihood_mask | nan_mask] = np.nan

    filtered = np.zeros_like(valid_arr)
    filtered[..., 0] = _median_filter_1d(valid_arr[..., 0], window_size)
    filtered[..., 1] = _median_filter_1d(valid_arr[..., 1], window_size)

    residual = np.abs(valid_arr - filtered)
    finite_residual = np.isfinite(residual).all(axis=-1)
    mad = np.nanmedian(residual, axis=0)
    thresh = np.maximum(anomaly_thresh * mad, 1.0)
    anomaly_mask = (
        (residual[..., 0] > thresh[..., 0])
        | (residual[..., 1] > thresh[..., 1])
    ) & finite_residual

    jump_mask = np.zeros((n_frames, n_keypoints), dtype=bool)
    if n_frames > 1:
        pair_valid = np.isfinite(valid_arr).all(axis=-1)
        velocity = np.where(
            pair_valid[:-1] & pair_valid[1:],
            np.linalg.norm(np.diff(valid_arr, axis=0), axis=-1),
            np.nan,
        )
        vel_median = np.nanmedian(velocity, axis=0)
        vel_thresh = np.maximum(vel_median * jump_scale, min_jump)
        large_jump = velocity > vel_thresh
        jump_mask[:-1] |= large_jump
        jump_mask[1:] |= large_jump

    bad_mask = likelihood_mask | nan_mask | anomaly_mask | jump_mask
    out = arr.copy()
    out[bad_mask] = np.nan

    interpolated_mask = np.zeros((n_frames, n_keypoints), dtype=bool)
    for kp in range(n_keypoints):
        for coord in range(2):
            missing_before = ~np.isfinite(out[:, kp, coord])
            out[:, kp, coord] = _interpolate_nans(
                out[:, kp, coord],
                max_gap_frames=max_interpolation_gap,
            )
            interpolated_mask[:, kp] |= (
                missing_before & np.isfinite(out[:, kp, coord])
            )

    out[..., 0] = _median_filter_1d(out[..., 0], window_size)
    out[..., 1] = _median_filter_1d(out[..., 1], window_size)

    report = DLCQualityReport(
        low_likelihood_mask=likelihood_mask,
        nan_mask=nan_mask,
        anomaly_mask=anomaly_mask,
        jump_mask=jump_mask,
        bad_mask=bad_mask,
        interpolated_mask=interpolated_mask,
        low_likelihood_ratio=float(likelihood_mask.mean()),
        bad_ratio=float(bad_mask.mean()),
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
