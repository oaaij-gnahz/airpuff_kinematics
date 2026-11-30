from collections import OrderedDict

import numpy as np


def _select_time_window(keypoints, timestamps, time_beg, time_end):
    keypoints = np.asarray(keypoints, dtype=np.float64)
    timestamps = np.asarray(timestamps, dtype=np.float64)

    if keypoints.ndim != 4 or keypoints.shape[-1] != 2:
        raise ValueError(
            "keypoints must have shape (n_trials, n_frames, n_keypoints, 2)"
        )
    if timestamps.ndim != 1 or timestamps.shape[0] != keypoints.shape[1]:
        raise ValueError("timestamps must have shape (n_frames,)")
    if not np.all(np.isfinite(timestamps)):
        raise ValueError("timestamps must contain only finite values")
    if np.any(np.diff(timestamps) < 0):
        raise ValueError("timestamps must be in non-decreasing order")
    if not np.isfinite(time_beg) or not np.isfinite(time_end):
        raise ValueError("time_beg and time_end must be finite")
    if time_beg > time_end:
        raise ValueError("time_beg must be less than or equal to time_end")

    in_window = (timestamps >= time_beg) & (timestamps <= time_end)
    return keypoints[:, in_window, :, :]


def calculate_excursion(keypoints, timestamps, time_beg, time_end):
    """
    Calculate total path length for each keypoint in an inclusive time interval.

    Segments containing non-finite coordinates are ignored; gaps are not bridged.

    Parameters
    ----------
    keypoints : ndarray of shape (n_trials, n_frames, n_keypoints, 2)
    timestamps : (n_frames,) in seconds, relative to the puff onset
    time_beg : float in seconds, relative to the puff onset
    time_end : float in seconds, relative to the puff onset

    Returns
    -------
    excursion : ndarray of shape (n_trials, n_keypoints)
    """
    positions = _select_time_window(keypoints, timestamps, time_beg, time_end)
    if positions.shape[1] < 2:
        return np.zeros((positions.shape[0], positions.shape[2]), dtype=np.float64)

    segment_vectors = np.diff(positions, axis=1)
    valid_segments = np.all(np.isfinite(positions[:, :-1]), axis=-1)
    valid_segments &= np.all(np.isfinite(positions[:, 1:]), axis=-1)
    segment_lengths = np.linalg.norm(segment_vectors, axis=-1)
    segment_lengths[~valid_segments] = 0.0
    return np.sum(segment_lengths, axis=1)

def calculate_joint_angle(positions):
    """
    Calculate joint angle for each consecutive-keypoint joint triplet.

    Each joint angle is measured at the middle keypoint of a consecutive
    three-keypoint chain. Angles are in degrees and lie between -180 and 180. 
    Sign of angle relates to dorsi- or plantar-flexion; but specific meanding 
    depends on coordinate system and the keypoint axis ordering.

    For example - keypoint has [Knee, Ankle, MTP] and XY are in frame pixel 
    coordinates (X right, Y down), then positive angle means dorsiflexed ankle;
    180 or -180 means extension; negative angle means plantarflxed ankle. 
    NaN in data means invalid angles.

    Parameters
    ----------
    positions : ndarray of shape (n_trials, n_frames, n_keypoints, 2)

    Returns
    ----------
    angles : ndarray of shape (n_trials, n_frames, n_keypoints-2)

    """
    left_vectors = positions[:, :, :-2, :] - positions[:, :, 1:-1, :]
    right_vectors = positions[:, :, 2:, :] - positions[:, :, 1:-1, :]
    cross = (
        left_vectors[..., 0] * right_vectors[..., 1]
        - left_vectors[..., 1] * right_vectors[..., 0]
    )
    dot = np.sum(left_vectors * right_vectors, axis=-1)
    angles = np.rad2deg(np.arctan2(cross, dot))
    
    valid_angles = np.all(np.isfinite(positions[:, :, :-2, :]), axis=-1)
    valid_angles &= np.all(np.isfinite(positions[:, :, 1:-1, :]), axis=-1)
    valid_angles &= np.all(np.isfinite(positions[:, :, 2:, :]), axis=-1)
    valid_angles &= np.linalg.norm(left_vectors, axis=-1) > 0
    valid_angles &= np.linalg.norm(right_vectors, axis=-1) > 0
    angles[~valid_angles] = np.nan
    return angles

def calculate_joint_angle_excursion(keypoints, timestamps, time_beg, time_end):
    """
    Calculate angular excursion for each consecutive-keypoint joint triplet.

    Each joint angle is measured at the middle keypoint of a consecutive
    three-keypoint chain. Rising and falling excursion are the summed positive
    and negative frame-to-frame angle changes, respectively. Angles are in 
    degrees and lie between -180 and 180. For interpretation of angles, see 
    `calculate_joint_angle()`;

    Parameters
    ----------
    keypoints : ndarray of shape (n_trials, n_frames, n_keypoints, 2)
    timestamps : (n_frames,) in seconds, relative to the puff onset
    time_beg : float in seconds, relative to the puff onset
    time_end : float in seconds, relative to the puff onset

    Returns
    -------
    ret : OrderedDict with the following fields:
        `total_angular_excursion` - ndarray of shape (n_trials, max(n_keypoints - 2, 0))
        `rising_angular_excursion` - ndarray of shape (n_trials, max(n_keypoints - 2, 0))
        `falling_angular_excursion` - ndarray of shape (n_trials, max(n_keypoints - 2, 0))
        Total excursion is the sum of rising and falling excursion.
            Joint angles with invalid coordinates and their adjacent changes are
            ignored; gaps are not bridged.
    """
    positions = _select_time_window(keypoints, timestamps, time_beg, time_end)
    n_trials, n_frames, n_keypoints, _ = positions.shape
    n_joints = max(n_keypoints - 2, 0)
    if n_frames < 2 or n_joints == 0:
        zeros = np.zeros((n_trials, n_joints), dtype=np.float64)
        ret = OrderedDict()
        ret["total_angular_excursion"] = zeros
        ret["rising_angular_excursion"] = zeros.copy()
        ret["falling_angular_excursion"] = zeros.copy()
        return ret

    angles_signed = calculate_joint_angle(positions)
    angles = abs(angles_signed)

    angle_changes = np.diff(angles, axis=1)
    valid_changes = np.isfinite(angles[:, :-1, :])
    valid_changes &= np.isfinite(angles[:, 1:, :])
    rising_changes = np.where(valid_changes & (angle_changes > 0), angle_changes, 0)
    falling_changes = np.where(valid_changes & (angle_changes < 0), -angle_changes, 0)
    rising_excursion = np.sum(rising_changes, axis=1)
    falling_excursion = np.sum(falling_changes, axis=1)
    total_excursion = rising_excursion + falling_excursion
    ret = OrderedDict()
    ret["total_angular_excursion"] = total_excursion
    ret["rising_angular_excursion"] = rising_excursion
    ret["falling_angular_excursion"] = falling_excursion
    return ret
