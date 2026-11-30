"""
This script only deals with kinematic data from DLC for airpuff data.
What it does (given a DLC experiment)
- Load DLC timeseries of all trials, and for each trial:
  - Stickplot visualization of leg movement
  - Quantify baseline and post-event movement
  - Quantify is there is stimulus-triggered movement
  - Quantify the onset time and extent of stim-triggered movement if it exists
- Filter trials based on movement
- Quantify the timecourse with unsupervised learning
  - Descriptive/categorical features and whole timeseries
  - Mean timecourse of class centers
"""

import os
import re
import time

import pandas as pd
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm
import tqdm
from PIL import Image, ImageDraw
from utils.dlc_quality import get_dlc_quality_module
# from umap import UMAP
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

# TODO obtain these information from upstream processing steps
FS = 200
FRAMES_BEFORE = 100
FRAMES_AFTER = 300
NFRAMES = FRAMES_BEFORE + FRAMES_AFTER + 1
# configurations
PUF_TIMERAGE_OI_SEC = [0, 0.5] # time range of interest for airpuff in seconds.

def load_dlc_one_puff(dlc_offline_h5path, bodyparts):
    dlc = pd.read_hdf(dlc_offline_h5path)
    scorer = dlc.keys()[0][0]
    dlc = dlc[scorer]

    n_bp = len(bodyparts)
    n_frames = dlc[bodyparts[0]]["x"].shape[0]
    # colors = plt.get_cmap("tab10")

    keypoints_arr = np.zeros((n_frames, n_bp, 2))
    likelihoods_arr = np.zeros((n_frames, n_bp))
    for i_bp, bp in enumerate(bodyparts):
        keypoints_arr[:, i_bp, 0] = dlc[bp]["x"]
        keypoints_arr[:, i_bp, 1] = dlc[bp]["y"]
        likelihoods_arr[:, i_bp] = dlc[bp]["likelihood"]
    # keypoints_array (ndarray): (N_frames, N_keypoints, 2).
    return keypoints_arr, likelihoods_arr


def _median_filter_1d(data, window_size=5):
    """Apply a 1D median filter on the first axis of a (frames, channels) array."""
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
    """Linearly interpolate nan values in a 1D array."""
    values = values.astype(np.float64)
    idx = np.arange(values.shape[0])
    valid = np.isfinite(values)
    if np.all(valid):
        return values
    if not np.any(valid):
        return values
    interp_values = values.copy()
    interp_values[~valid] = np.interp(idx[~valid], idx[valid], values[valid])
    return interp_values

def dlc_postprocess(arr, likelihood_arr, window_size=3, anomaly_thresh=7.0, jump_scale=7.0, min_jump=20.0):
    """Postprocess DLC keypoints: median filter, detect anomalies, interpolate missing frames.

    Parameters
    ----------
    arr : ndarray
        (N_frames, N_keypoints, 2) DLC x/y coordinates.
    likelihood_arr : ndarray
        (N_frames, N_keypoints) DLC likelihoodses.
    window_size : int
        Median filter window size in frames.
    anomaly_thresh : float
        Multiplier for the MAD-based anomaly threshold.
    jump_scale : float
        Multiplier for the velocity jump threshold.
    min_jump : float
        Minimum pixel jump considered an anomaly.

    Returns
    -------
    ndarray
        Postprocessed coordinates, same shape as input.
    """
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] != 2:
        raise ValueError("arr must have shape (N_frames, N_keypoints, 2)")
    n_frames, n_keypoints, _ = arr.shape
    if n_frames < 1:
        return arr.copy()
    # print("Postprocess: total frames =", n_frames)

    filtered = np.zeros_like(arr)
    filtered[..., 0] = _median_filter_1d(arr[..., 0], window_size)
    filtered[..., 1] = _median_filter_1d(arr[..., 1], window_size)

    residual = np.abs(arr - filtered)
    mad = np.median(residual, axis=0)
    thresh = np.maximum(anomaly_thresh * mad, 1.0)

    anomaly_mask = (
        (residual[..., 0] > thresh[..., 0]) |
        (residual[..., 1] > thresh[..., 1])
    ) # (N_frames, N_keypoints)
    # print("Anamoly by bodypart:", np.sum(anomaly_mask.astype(int), axis=0))

    likelihood_mask = (likelihood_arr < 0.9)
    # print("Low confidence by bodypart:", np.sum(likelihood_mask.astype(int), axis=0))

    velocity = np.linalg.norm(np.diff(arr, axis=0), axis=-1)
    if n_frames > 1:
        vel_median = np.median(velocity, axis=0)
        vel_thresh = np.maximum(vel_median * jump_scale, min_jump)
        jump_mask = np.zeros((n_frames, n_keypoints), dtype=bool)
        jump_mask[1:] |= velocity > vel_thresh
        jump_mask[:-1] |= velocity > vel_thresh
    else:
        jump_mask = np.zeros((n_frames, n_keypoints), dtype=bool)
    # print("Jump by bodypart:", np.sum(jump_mask.astype(int), axis=0))
    
    nan_mask = ~np.isfinite(arr[..., 0]) | ~np.isfinite(arr[..., 1])
    # print("Nan by bodypart:", np.sum(nan_mask.astype(int), axis=0))

    # bad_mask = anomaly_mask | jump_mask | nan_mask | likelihood_mask
    bad_mask = jump_mask | nan_mask | likelihood_mask

    # print("Bad by bodypart:", np.sum(bad_mask.astype(int), axis=0))


    out = filtered.copy()
    out[bad_mask] = np.nan

    for kp in range(n_keypoints):
        out[:, kp, 0] = _interpolate_nans(out[:, kp, 0])
        out[:, kp, 1] = _interpolate_nans(out[:, kp, 1])

    # out[..., 0] = _median_filter_1d(out[..., 0], window_size)
    # out[..., 1] = _median_filter_1d(out[..., 1], window_size)

    return out


def generate_fpath_and_h5paths(vids_dir_, raw_vid_fname_pattern_, dlc_dir_=None):
    if dlc_dir_ is None:
        dlc_dir_ = vids_dir_

    all_video_files = os.listdir(vids_dir_)
    all_dlc_files = os.listdir(dlc_dir_)
    vid_matches = list(map(raw_vid_fname_pattern_.match, all_video_files))
    vid_matches = sorted(list(filter(lambda x: x is not None, vid_matches)), key=lambda x: x[1])
    trial_idstrs = list(map(lambda x: x[1], vid_matches))
    vid_fpaths = []
    dlc_offline_h5paths = []
    for m in vid_matches:
        # m[0] is file name; m[1] is the file id string
        vid_fpath = os.path.join(vids_dir_, m[0])
        h5name = list(filter(lambda x: x.startswith(m[1]+"DLC") and x.endswith(".h5"), all_dlc_files))
        if len(h5name)!=1:
            raise AssertionError("Expected exactly 1 h5 file, but found %d:\n    %s"%(len(h5name), "\n    ".join(h5name)))
        h5name = h5name[0]
        h5_fpath = os.path.join(dlc_dir_, h5name)
        vid_fpaths.append(vid_fpath)
        dlc_offline_h5paths.append(h5_fpath)
    return vid_fpaths, dlc_offline_h5paths, trial_idstrs


def plot_keypoints_timeseries_clus(axes, keypoints_proc, timestamps, shade_range_sec, bodyparts, fs, trial_colors, range_display="overlay"):
    """
    bodyparts : list of strings
    keypoints : ndarray of shape (n_trials, n_frames, n_keypoints, 2)
    savepath : str
    range_display: "overlay" or "std"

    For each bodypart, plot the x and y coordinates over time.
    """
    # For each bodypart, plot the x and y coordinates over time
    # There will be (n_bodyparts) subplots, each subplot is a twin y-axis with x and y coordinates
    # x-axis is time; plot mean and std of the trials
    n_trials, n_frames, n_bodyparts, _ = keypoints_proc.shape
    # n_bodyparts = len(bodyparts)
    t = timestamps # alias
    assert n_frames == NFRAMES
    # fig, axes = plt.subplots(n_bodyparts, 2, figsize=(10, 5*n_bodyparts), sharex=True)
    for i_bp, bp in enumerate(bodyparts):
        ax, ax1 = axes[i_bp, :]
        ax.set_xlabel("Time (s)")
        ax1.set_xlabel("Time (s)")
        ax.set_title(bp + " X")
        ax1.set_title(bp + " Y")
        ax.set_ylabel("X Position (pixels)")
        ax1.set_ylabel("Y Position (pixels)")
        ax1.invert_yaxis()
        ax.set_xlim(t[0], t[-1])
        ax1.set_xlim(t[0], t[-1])
        ax.set_ylim(-100, 100) # unit: pixels
        ax1.set_ylim(200, -200) # unit: pixels
        # Plot x and y coordinates
        x = keypoints_proc[:, :, i_bp, 0].mean(axis=0)
        y = keypoints_proc[:, :, i_bp, 1].mean(axis=0)
        
        l0, = ax.plot(t, x, label=f"{bp} x", color=trial_colors[0])
        l1, = ax1.plot(t, y, label=f"{bp} y", color=trial_colors[0])
        ax.axvline(0, color="k", linestyle="--")
        ax1.axvline(0, color="k", linestyle="--")
        # Shade the range of interest
        if shade_range_sec is not None:
            shade_start = shade_range_sec[0]
            shade_end = shade_range_sec[1]
            ax.axvspan(shade_start, shade_end, color="gray", alpha=0.2)
            ax1.axvspan(shade_start, shade_end, color="gray", alpha=0.2)
        if range_display == "std":
            x_std = keypoints_proc[:, :, i_bp, 0].std(axis=0)
            y_std = keypoints_proc[:, :, i_bp, 1].std(axis=0)
            ax.fill_between(t, x-x_std, x+x_std, alpha=0.2, color=trial_colors[0])
            ax1.fill_between(t, y-y_std, y+y_std, alpha=0.2, color=trial_colors[0])
        elif range_display == "overlay":
            # Plot all trials
            ax.plot(t,  keypoints_proc[:, :, i_bp, 0].T, color=trial_colors[0], alpha=0.1)
            ax1.plot(t, keypoints_proc[:, :, i_bp, 1].T, color=trial_colors[0], alpha=0.1)
        # lines = [l0, l1]
        # labels = [line.get_label() for line in lines]
        # ax.legend(lines, labels)


def plot_keypoints_timeseries_singletrials(keypoints, bodyparts, trial_idstrs, savedir, fs):
    """
    bodyparts : list of strings [n_kepoints]
    keypoints : ndarray of shape (n_trials, n_frames, n_keypoints, 2)
    trial_idstrs : list of strings [n_trials]
    savedir : str

    For each bodypart, plot the x and y coordinates over time.
    """
    # For each bodypart, plot the x and y coordinates over time
    # There will be (n_bodyparts) subplots, each subplot is a twin y-axis with x and y coordinates
    # x-axis is time; plot mean and std of the trials
    n_trials, n_frames, n_bodyparts, _ = keypoints.shape
    # n_bodyparts = len(bodyparts)
    assert n_frames == NFRAMES
    os.makedirs(savedir, exist_ok=True)
    for i_trial in tqdm.tqdm(range(n_trials), total=n_trials, desc="Plotting keypoints timeseries of each trial"):
        fig, axes = plt.subplots(n_bodyparts, 1, figsize=(10, 5*n_bodyparts), sharex=True)
        t = (np.arange(n_frames) - FRAMES_BEFORE)/ fs
        for i_bp, bp in enumerate(bodyparts):
            ax = axes[i_bp]
            ax.set_xlabel("Time (s)")
            ax.set_title(bp)
            ax.set_ylabel("X Position (pixels)")
            ax1 = ax.twinx()
            ax1.set_ylabel("Y Position (pixels)", color="r")
            ax1.invert_yaxis()
            # Plot x and y coordinates
            x = keypoints[i_trial, :, i_bp, 0]
            y = keypoints[i_trial, :, i_bp, 1]
            l0, = ax.plot(t, x, label=f"{bp} x", color="k")
            l1, = ax1.plot(t, y, label=f"{bp} y", color="r")
            ax.axvline(0, color="k", linestyle="--")
            lines = [l0, l1]
            labels = [line.get_label() for line in lines]
            ax.legend(lines, labels)
        savepath = os.path.join(savedir, f"{trial_idstrs[i_trial]}.png")
        plt.tight_layout()
        plt.savefig(savepath)
        plt.close(fig)


def plot_keypoints_stickplot_singletrials(keypoints, bodyparts, trial_idstrs, savedir, fs):
    """
    Save one stickplot per trial, overlaying poses colored by time.

    Adjacent bodyparts in `bodyparts` are connected, so the list should be
    ordered along the limb (for example, Ankle, MTP, Toe).
    """
    n_trials, n_frames, n_bodyparts, _ = keypoints.shape
    assert n_frames == NFRAMES
    if n_bodyparts != len(bodyparts):
        raise ValueError("bodyparts must match the keypoint dimension")

    os.makedirs(savedir, exist_ok=True)
    t = (np.arange(n_frames) - FRAMES_BEFORE) / fs
    cmap = plt.get_cmap("coolwarm")
    norm = TwoSlopeNorm(vmin=float(t[0]), vcenter=0, vmax=float(t[-1]))
    event_frame = FRAMES_BEFORE

    for i_trial in tqdm.tqdm(range(n_trials), total=n_trials, desc="Plotting stickplots of each trial"):
        trial_keypoints = keypoints[i_trial]
        frame_segments = np.stack(
            (trial_keypoints[:, :-1, :], trial_keypoints[:, 1:, :]),
            axis=2,
        )# (n_frames, n_bodyparts-1, 2[limbs], 2[XY])
        valid_segments = np.ones((n_frames, n_bodyparts-1), dtype=bool) # (n_frames, n_boydparts-1) boolean
        # valid_segments = np.isfinite(frame_segments).all(axis=(2, 3)) # (n_frames, n_boydparts-1) boolean
        segment_times = np.broadcast_to(t[:, None], valid_segments.shape)[valid_segments] # (sum(valid_segments), )
        segments = frame_segments[valid_segments] # (sum(valid_segments), 2[limbs], 2[XY])

        fig, ax = plt.subplots(figsize=(7, 7))
        if len(segments):
            sticks = LineCollection(
                segments,
                cmap=cmap,
                norm=norm,
                linewidths=1.8,
                alpha=0.8,
            )
            sticks.set_array(segment_times)
            ax.add_collection(sticks)

            points = trial_keypoints.reshape(-1, 2)
            valid_points = np.isfinite(points).all(axis=1)
            point_times = np.repeat(t, n_bodyparts)[valid_points]
            points = points[valid_points]
            ax.scatter(
                points[:, 0],
                points[:, 1],
                c=point_times,
                cmap=cmap,
                norm=norm,
                s=8,
                zorder=2,
            )
            fig.colorbar(sticks, ax=ax, label="Time relative to stimulus (s)")

        event_points = trial_keypoints[event_frame]
        for i_bp in range(n_bodyparts - 1):
            pair = event_points[i_bp:i_bp + 2]
            if np.isfinite(pair).all():
                ax.plot(pair[:, 0], pair[:, 1], color="black", linewidth=2.8, zorder=4)
        valid_event_points = np.isfinite(event_points).all(axis=1)
        ax.scatter(
            event_points[valid_event_points, 0],
            event_points[valid_event_points, 1],
            color="black",
            s=18,
            zorder=5,
        )

        ax.set_title(trial_idstrs[i_trial])
        ax.set_xlabel("X Position (pixels)")
        ax.set_ylabel("Y Position (pixels)")
        ax.invert_yaxis()
        ax.set_aspect("equal", adjustable="datalim")
        ax.legend(
            handles=[
                Line2D([0], [0], color=cmap(0.25), linewidth=2, label="Baseline (t < 0)"),
                Line2D([0], [0], color=cmap(0.75), linewidth=2, label="Post-stim (t > 0)"),
                Line2D([0], [0], color="black", linewidth=2.8, label="Stimulus (t = 0)"),
            ],
            loc="best",
        )

        savepath = os.path.join(savedir, f"{trial_idstrs[i_trial]}.png")
        plt.tight_layout()
        plt.savefig(savepath)
        plt.close(fig)


def select_trials_getmask(keypoints, timestamps):
    """
    keypoints : ndarray of shape (n_trials, n_frames, n_keypoints, 2)
    timestamps : (n_frames,) in seconds, relative to the puff onset
    """
    n_trials, n_frames, n_bodyparts, _ = keypoints.shape
    assert n_frames == NFRAMES
    tmask_bsl = (timestamps<0)
    tmask_puf = (timestamps>=PUF_TIMERAGE_OI_SEC[0]) & (timestamps<=PUF_TIMERAGE_OI_SEC[1])
    # calculate baseline means and stds and use those for baseline correction and trial selection
    # bsl_means = keypoints[:, tmask_bsl, :, :].mean(axis=1, keepdims=True) # (n_trials, 1, n_bodyparts, 2)
    bsl_stds  = keypoints[:, tmask_bsl, :, :].std(axis=1, keepdims=True) # (n_trials, 1, n_bodyparts, 2)
    bsl_std_thresh = np.mean(bsl_stds, axis=0, keepdims=True) + np.std(bsl_stds, axis=0, keepdims=True) # (1, 1, n_bodyparts, 2) 2 stds of the baseline stds
    trial_keep_mask = np.all(bsl_stds < bsl_std_thresh, axis=(1, 2, 3))  # (n_trials,)
    n_trials_kept = np.sum(trial_keep_mask)
    print(f"Keeping {n_trials_kept}/{n_trials} trials based on baseline stds.")
    return trial_keep_mask
    # baseline correction
    # keypoints -= bsl_means
    # print(keypoints.shape)
    # print(trial_keep_mask.shape)
    # print(tmask_puf.shape)
    # keypoints = keypoints[trial_keep_mask, :, :, :]  # Keep only trials that have stds below the threshold
    # keypoints_doi = keypoints[:, tmask_puf, :, :]  # Keep only the puff period
    # keypoints_featarr = keypoints_doi.reshape(n_trials_kept, -1)  # (n_trials_kept, n_frames * n_bodyparts * 2)
    # dim red
    # dimred = PCA(random_state=42)
    # dimred = UMAP(n_neighbors=30, n_components=2, random_state=42)
    # trial_red = dimred.fit_transform(keypoints_featarr)
    # # clus = GaussianMixture(n_components=2, random_state=42)
    # n_clusters = 3
    # clus = KMeans(n_clusters=n_clusters, random_state=42)
    # clus_labels = clus.fit_predict(trial_red)
    # cmap = plt.get_cmap("tab10")
    # trial_colors = [cmap(cl) for cl in clus_labels]
    # # trial_umap is (n_trials_kept, 2)
    # plt.figure()
    # plt.scatter(trial_red[:, 0], trial_red[:, 1], c=trial_colors, cmap="tab10", s=10)
    # plt.title("Dimred of trials")
    # plt.xlabel("Latent 1")
    # plt.ylabel("Latent 2")
    # plt.savefig(os.path.join(proc_folder, "dimred_trials.png"))
    # plt.close()

    # fig, axes = plt.subplots(n_bodyparts, 2, figsize=(10, 5*n_bodyparts), sharex=True)
    # for n in range(n_clusters):
    #     trial_mask = (clus_labels == n)
    #     print(f"Cluster {n}: {np.sum(trial_mask)} trials")
    #     keypoints_clus = keypoints[trial_mask, :, :, :]
    #     trial_colors_clus = [trial_colors[i] for i in range(len(trial_colors)) if trial_mask[i]]
    #     plot_keypoints_timeseries_clus(
    #         axes, keypoints_clus, timestamps, (0, 0.5), bodyparts, FS,
    #         trial_colors=trial_colors_clus, range_display="overlay"
    #     )
    # plt.tight_layout()
    # plt.savefig(os.path.join(proc_folder, "keypoints_timeseries_clusters.png"))
    # plt.close()
    
    # plt.figure()
    # plt.hist(trial_red[:, 1], bins=10, color="k", alpha=0.5)
    # plt.title("Histogram of Latent 2")
    # plt.xlabel("Latent 2")
    # plt.ylabel("Count")
    # plt.savefig(os.path.join(proc_folder, "hist_latent2.png"))
    # plt.close()



if __name__ == "__main__":

    proc_folder = "/storage/wd_pcie1_4T/hannah/airpuffVideoTrials/FS58_20261005/proc"
    vid_folder = "/storage/wd_pcie1_4T/hannah/airpuffVideoTrials/FS58_20261005/alltrials"
    dlc_folder = "/storage/wd_pcie1_4T/hannah/results_AirpuffV2.2DLC/FS58_20261005/shuffle7_20260624"

    raw_vid_fname_pattern = re.compile("^(run[0-9+]_puff[0-9]+)\\.mp4$")
    trial_id_pattern = re.compile("^run([0-9]+)_puff([0-9]+)")
    bodyparts = ["Knee", "Ankle", "MTP", "Toe"] # ["hip", "knee", "ankle", "mtp", "toe"]

    os.makedirs(proc_folder, exist_ok=True)
    vid_fpaths, dlc_offline_h5paths, trial_idstrs_all = generate_fpath_and_h5paths(
        vid_folder, raw_vid_fname_pattern, dlc_dir_=dlc_folder)
    n_trials_all = len(trial_idstrs_all)
    keypoints_by_trial_all = []
    bad_ratios = []
    for h5_fpath in dlc_offline_h5paths:
        pos_arr, cfd_arr = load_dlc_one_puff(h5_fpath, bodyparts)
        keypoints_by_trial_all.append(dlc_postprocess(pos_arr, cfd_arr))
        bad_ratio = np.sum(cfd_arr<0.9)/cfd_arr.size # confidence threshold
        bad_ratios.append(bad_ratio)
    keypoints_by_trial_all = np.stack(keypoints_by_trial_all) # (n_trials, n_frames, n_keypoints, 2)
    bad_ratios = np.stack(bad_ratios) # (n_trials)
    # 1st filtering of trials: discard DLC-low-confidence trials
    dlcbad_mask = bad_ratios > 0.2
    print("Bad trials:", np.sum(dlcbad_mask.astype(int)), "/", len(dlcbad_mask))
    # viz discarded trials
    print("Bodyparts:", bodyparts)
    plot_keypoints_stickplot_singletrials(
        keypoints_by_trial_all[dlcbad_mask, :, :], bodyparts,  [trial_idstrs_all[i_trial] for i_trial in range(n_trials_all) if dlcbad_mask[i_trial]],
        os.path.join(proc_folder, "keypoints_stickplots_singletrials_dlcbad"), FS
    )
    keypoints_by_trial = keypoints_by_trial_all[~dlcbad_mask, :, :]
    trial_idstrs = [trial_idstrs_all[i_trial] for i_trial in range(n_trials_all) if not(dlcbad_mask[i_trial])]
    n_trials_dlcoka = len(trial_idstrs)
    
    # 2nd filtering of trials: discard trials with too much baseline movement
    t = (np.arange(NFRAMES) - FRAMES_BEFORE) / FS  # time in seconds, relative to the puff onset
    trials_mask = select_trials_getmask(keypoints_by_trial, t)
    # viz discarded trials
    plot_keypoints_stickplot_singletrials(
        keypoints_by_trial[~trials_mask, :, :], bodyparts,  [trial_idstrs[i_trial] for i_trial in range(n_trials_dlcoka) if not(trials_mask[i_trial])],
        os.path.join(proc_folder, "keypoints_stickplots_singletrials_bhvbad"), FS
    )
    # apply the mask for good trials -> this is finalized accepted trials
    keypoints_by_trial = keypoints_by_trial[trials_mask, :, :]
    trial_idstrs = [trial_idstrs[i_trial] for i_trial in range(n_trials_dlcoka) if trials_mask[i_trial]]
    # viz trial selection results trial by trial
    plot_keypoints_stickplot_singletrials(
        keypoints_by_trial, bodyparts, trial_idstrs,
        os.path.join(proc_folder, "keypoints_stickplots_singletrials_good"), FS
    )
    # save the names of good trials
    txtpath = os.path.join(proc_folder, "good_trialnames.txt")
    ftxt = open(txtpath, "w")
    ftxt.writelines(map(lambda x: x+"\n", trial_idstrs))
    ftxt.close()
    # TODO also select trials with strong muscle movement?

    # TODO calculate vector angles and linear (joint) and angular (vector) velocites
    