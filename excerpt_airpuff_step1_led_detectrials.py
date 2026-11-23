"""
Parse peri-airpuff videos for all segments in one experiment(i.e. 1 day)
  - This script parses airpuff videos using the LED light that dims upon airpuff onset. Therefore it is resilient to frame loss. It requries manual verification.
    - It does not work with the videos without the LED light in view. Those videos are prone to frame loss because the only sync is an Intan digital port marking the start of video.
  - Intended usage of this script:
    - Obtain all putative events for each run (more than actual airpuffs because of glitches/movement in LED)
    - If # putative events < # actual airpuffs or any actual airpuffs are not captured here, you gotta manually redo it by either (i) redrawing ROI or (ii) modifying threshold
    - Intermediate results cached on disk from this step [for each run (aka. segment)]:
        - ROI box coordinates. -> Redraw by modifying `REDO_ROI_RUNNUMS` (manually labeled via CV2 GUI)
        - synchronization signal (LED/ROI intensity) -> Recalculate by modifying `REDO_SYNCHSINGAL`; if ROI is redrawn then sync signal is recalculated regardless.
        - Calculating sync signals each run takes around 1-2 minute. (iterating over all frames and sum the ROI pixel values)
    - Onset detection and trial parsing are redone each time you run this script using the CALC_THRESHOLD function you defined at the time

NOTE the determination of subdirectory names of each segment is messy and may be prone to error
These videos are stored in the raw data folder of each segment
"""
import os
import re
from collections import OrderedDict
import json
import gc
import traceback
import time
import shutil

import numpy as np
import cv2
import pynwb
from pynwb import NWBFile, NWBHDF5IO
import tqdm
import matplotlib
matplotlib.use("Agg")  # Use non-interactive backend for saving figures
# matplotlib.use("TkAgg")  # Use non-interactive backend for saving figures
import matplotlib.pyplot as plt

from utils_project_specific_io import get_segment_ranges_samples, get_triggers
from utils.nwb_utils import add_getitem_nwbseries
from utils.video_manip import VideoFolder

# ============================CONFIGS===========================================
# whether to redo drawing the ROI
RUNNUMS_TO_PROCESS = [1,2,3,4,5,6]
RUNNUMS_TO_REDRAW_ROI = []
# whether to redo calculating the LED intensities from all frames as a timeseries
REDO_SYNCHSINGAL = False
# whether to add a "marker" at the corner of the video frame. The "marker" is a dark patch that turns white upon detected airpuff onset.
# Turn on for debugging and off for generating videos for DLC
ADD_MARKER = False

# how to calculate threshold. Might need to edit this function for specific runs
def CALC_THRESHOLD(timeseries1d: np.ndarray) -> float | np.float64:
    """
    Determine a threshold for the 1darray `timeseries1d` which stores putative intensity of LED over time.
    When intensity goes below threshold, an airpuff might be triggered.
    Might need to change how threshold is calculated for specific use case.
    """
    # sync_th = (np.median(sync_signals) + np.min(sync_signals))/2
    # sync_th = (3*np.median(sync_signals) + np.min(sync_signals))/4
    # sync_th = (np.median(sync_signals) + np.percentile(sync_signals, 1))/2
    sync_th = np.percentile(timeseries1d, 1)
    # sync_th = 100
    return sync_th

# ============================END CONFIGS=======================================

def get_roi_from_video(video_obj, gui_desc):
    """
    Get ROI from a video object by letting user select it interactively.
    video_obj : str (path to video file) or cv2.VideoCapture object
    Begged from ChatGBD
    """
    if isinstance(video_obj, str):
        # Open video file
        cap = cv2.VideoCapture(video_obj)
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {video_obj}")
        old_fr_idx = None
    elif isinstance(video_obj, cv2.VideoCapture):
        cap = video_obj
        old_fr_idx = cap.get(cv2.CAP_PROP_POS_FRAMES)
        iframe = int(30*old_fr_idx) # jump to the frame at 30 seconds TODO tune this
        cap.set(cv2.CAP_PROP_POS_FRAMES, iframe)  # Reset to the first frame
    # Read the first frame
    ret, frame = cap.read()
    if not ret:
        raise RuntimeError("Failed to read the first frame from the video.")
    # release video or restore state
    if old_fr_idx is None:
        cap.release()
    else:
        cap.set(cv2.CAP_PROP_POS_FRAMES, old_fr_idx)
    # ROI GUI
    roi = cv2.selectROI(gui_desc, frame, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow(gui_desc)
    return roi  # (x, y, w, h)

def get_video_fps(video_obj):
    if isinstance(video_obj, str):
        # Open video file
        cap = cv2.VideoCapture(video_obj)
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {video_obj}")
    elif isinstance(video_obj, cv2.VideoCapture):
        cap = video_obj
    fps = cap.get(cv2.CAP_PROP_FPS)
    if isinstance(video_obj, str):
        cap.release()
    return fps

def parse_videos_one_segment(seg_vid_dir, puf_onset_frames, frames_before, frames_after, *, add_marker, outputdir):
    """
    Parse peri-puff videos for one segment
    TODO expand to DLC results. Assume their indexing is the same as frame in video (no deletion of frames)

    Parameters
    ----------
    seg_vid_dir : video directory of the segment
    puf_onset_frames : (n_airpuffs,) ndarray of frame indices of airpuff onsets.
    frames_before : how many frames before the puf onset to get
    frames_after  : how many frames after the puf onset to get
    add_marker : whether to add marker to frames indicating puff onset frame.
    """
    vf = VideoFolder(seg_vid_dir, suffix=".avi")
    vid_fps = vf.frame_rate
    # cosmetic video rendering setup
    if add_marker:
        vid_w, vid_h = vf.frame_size
        blk_w, blk_h = int(np.ceil(vid_w/20)), int(np.ceil(vid_h/20))
    # if os.path.exists(outputdir):
    #     print("Output directory already exists. Will NOT modify contents inside: %s"%(outputdir))
    #     return
    if os.path.exists(outputdir):
        shutil.rmtree(outputdir)
    os.makedirs(outputdir, exist_ok=True)
    # synchronization signals
    puf_onset_frames_vid = np.array(puf_onset_frames, dtype=int)
    n_puffs = len(puf_onset_frames_vid)
    for i_puf in tqdm.tqdm(range(n_puffs)):
        # at exactly which second each airpuff onsets, relative to video start (precise to sync signal sampling interval)
        # puf_onset_sec_vid = puf_onset_secs_vid[i_puf]
        puf_onset_frame_vid = puf_onset_frames_vid[i_puf]
        excerpt_beg_frame = puf_onset_frame_vid-frames_before
        excerpt_end_frame = puf_onset_frame_vid+frames_after
        # assert excerpt_beg_frame >= 0, "Excerpt beg frame is negative. Check the video length"
        if excerpt_end_frame >= vf.frame_counts_exsum[-1]:
            print("Excerpt end frame for trial #%d is larger than video length. Skipped" % (i_puf))
            continue
        if excerpt_beg_frame < 0:
            print("Excerpt beg frame for trial #%d is negative. Skipped" % (i_puf))
            continue
        # frame stamps of interest
        frame_inds = np.arange(excerpt_beg_frame, excerpt_end_frame+1)
        export_path = os.path.join(outputdir, "puff%d.mp4"%(i_puf))
        try:
            if not add_marker:
                vf.export_continous_frames(frame_inds[0], frame_inds[-1], export_path)
            else:
                frames_list = vf.export_continous_frames(frame_inds[0], frame_inds[-1], None)
                # write
                writer = cv2.VideoWriter(export_path, cv2.VideoWriter_fourcc(*'mp4v'), vid_fps, vf.frame_size)
                for i_frame, frame in enumerate(frames_list):
                    # make the dark patch
                    if i_frame < frames_before:
                        frame[:blk_h, :blk_w, ...] = 0
                    else:
                        frame[:blk_h, :blk_w, ...] = 255
                    writer.write(frame)
                writer.release()
        except Exception as e:
            print("="*40)
            print("Error when parsing trial #%d (airpuff onset frame %d)"%(i_puf, puf_onset_frame_vid))
            print("="*40)
            print(traceback.format_exc())

def parse_videos_one_experiment(exp_raw_dir, exp_proc_dir, output_dirname, frames_before, frames_after, add_marker, *, run_numbers=None):
    """Parse peri-airpuff videos for all segments in one experiment(i.e. 1 day)"""
    nwb_path = os.path.join(exp_proc_dir, "converted.nwb")
    segment_beg_samples_json_path = os.path.join(exp_proc_dir, "begin_samples_dict.json")
    nwbio = NWBHDF5IO(nwb_path, "r")
    read_nwbfile = nwbio.read()
    wrapperTimeSeries = add_getitem_nwbseries(pynwb.TimeSeries)
    # cam_series = wrapperTimeSeries(read_nwbfile.processing["din_sync"]["din_sync_vid"])
    puf_series = wrapperTimeSeries(read_nwbfile.processing["din_sync"]["din_sync_puf"])
    # fs = cam_series.obj.rate
    # assert puf_series.obj.rate==fs
    # load segment range LUT (only keeping valid runs by folder name)
    with open(segment_beg_samples_json_path, "r") as f:
        segment_beg_ind_lut = json.load(f, object_pairs_hook=OrderedDict)
    segment_oi_range_dict = get_segment_ranges_samples(segment_beg_ind_lut, key_type="segment_dir")
    n_segs = len(segment_oi_range_dict)
    print(segment_oi_range_dict)
    # prepare info for each seg/run
    npuffs_by_seg = OrderedDict()
    os.makedirs(output_dirname, exist_ok=True)
    seg_viddirs = OrderedDict()
    # determine the ROI for which runs are already done and which need redo.
    rois_path = os.path.join(output_dirname, "segment_led_rois.json")
    if os.path.exists(rois_path):
        print("Loading existing ROIs at %s."%(rois_path))
        with open(rois_path, "r") as f:
            seg_rois = json.load(f, object_pairs_hook=OrderedDict)
        roi_dirty_by_run = {run_num: False for run_num in range(1, n_segs+1)}
    else:
        seg_rois = OrderedDict()
        roi_dirty_by_run = {run_num: True for run_num in range(1, n_segs+1)}
    # clear ROI info from the run numbers to redo
    for redo_roi_run_num in RUNNUMS_TO_REDRAW_ROI:
        match_segk = list(filter(lambda k: ("run%d"%(redo_roi_run_num) in k), seg_rois.keys()))
        assert len(match_segk) <= 1
        assert redo_roi_run_num in roi_dirty_by_run
        if len(match_segk) == 1:
            seg_rois.pop(match_segk[0])
        roi_dirty_by_run[redo_roi_run_num] = True
    # get ROIs from videos (manually label); each run is a segment
    for i_seg, seg_name in enumerate(segment_oi_range_dict):
        run_num = int(re.search("run([0-9]+)", seg_name)[1])
        assert run_num == i_seg + 1
        if run_numbers and (run_num not in run_numbers):
            continue
        seg_name_mnt = seg_name.replace("/storage/usb8t_hdd", "/home/luisdp/mnt_jz_usb8t")
        seg_vid_dir = os.path.abspath(os.path.join(seg_name_mnt, os.pardir))
        seg_vid_fpath = list(filter(
            lambda x: x.endswith(".avi") or x.endswith(".mp4"),
            os.listdir(seg_vid_dir)
        ))
        assert len(seg_vid_fpath) > 0, "No video found in segment directory: %s"%(seg_vid_dir)
        if (seg_name not in seg_rois) or (roi_dirty_by_run[run_num]):
            seg_vid_fpath = os.path.join(seg_vid_dir, seg_vid_fpath[0])
            gui_desc = "Select ROI for Run%d/%d"%(run_num, n_segs)
            roi = get_roi_from_video(seg_vid_fpath, gui_desc)
            seg_rois[seg_name] = roi
            # print("ROI", roi)
        seg_viddirs[seg_name] = seg_vid_dir
    # save updated ROIs if those for any run is updated
    if any(roi_dirty_by_run.values()):
        print("Saving ROIs to %s"%(rois_path))
        with open(rois_path, "w") as f:
            json.dump(seg_rois, f, indent=4)
    # load ROI/LED intensity as a timeseries
    bad_runs = []
    for seg_name in segment_oi_range_dict:
        beg_ind, end_ind = segment_oi_range_dict[seg_name]
        puf_series_np = puf_series[beg_ind:end_ind].astype(int)
        puf_onset_inds_ephys = get_triggers(puf_series_np, refractory_period_samples=15000)
        n_puffs_in_seg = len(puf_onset_inds_ephys)
        npuffs_by_seg[seg_name] = n_puffs_in_seg
        run_num = int(re.search("run([0-9]+)", seg_name)[1])
        if run_numbers and (run_num not in run_numbers):
            continue
        # excerpt the ROI from the videos and caculate the sync signal
        x, y, w, h = seg_rois[seg_name]
        seg_vid_dir = seg_viddirs[seg_name]
        # prepare output directories
        seg_vid_subdir = os.path.basename(seg_vid_dir)
        ouput_dir_thisrun = os.path.join(output_dirname, seg_vid_subdir)
        vids_dirname = "parsed_putative_trialvids"
        if add_marker:
            vids_dirname += "_marker"
        vids_dir_thisrun = os.path.join(ouput_dir_thisrun, vids_dirname)
        os.makedirs(vids_dir_thisrun, exist_ok=True)
        
        vf = VideoFolder(seg_vid_dir, suffix=".avi")
        fps = vf.frame_rate
        # TODO read camera onset din and subtract that for rough alignment
        # din_onset_inds_frame = int(puf_onset_inds_ephys/30000*fps)
        sync_func = lambda frame: np.mean(frame[y:y+h, x:x+w, :])
        sync_signal_path = os.path.join(ouput_dir_thisrun, "sync_signal.npy")
        if (not REDO_SYNCHSINGAL) and (not roi_dirty_by_run[run_num])and os.path.exists(sync_signal_path):
            print("Sync signal already exists at %s. Loading..."%(sync_signal_path))
            sync_signals = np.load(sync_signal_path)
        else:
            print("Itering over all frames to calculate sync signal")
            ts = time.time()
            sync_signals = np.array(vf.map_frames(0, vf.frame_counts_exsum[-1]-1, sync_func))
            print("Sync signal extraction took %.2f seconds"%(time.time()-ts))
            np.save(sync_signal_path, sync_signals)
        # print("Sync signal shape:", sync_signals.shape)
        sync_th = CALC_THRESHOLD(sync_signals)  # thresholding
        sync_digital = (sync_signals < sync_th).astype(int)  # thresholding
        # print("Sync signal (digital) shape:", sync_digital.shape)
        # print(len(sync_digital.shape))
        # here refractory_period_samples means how many frames to ignore after a trigger
        refractory_period_samples = int(1.2*fps)
        stable_duration_samples = int(0.05*fps)
        stable_duration_residency = 0.1
        puf_onset_frames_segment = get_triggers(
            sync_digital, refractory_period_samples=refractory_period_samples,
            stable_duration_samples=stable_duration_samples,
            stable_duration_residency=stable_duration_residency
        )
        if len(puf_onset_frames_segment)>n_puffs_in_seg:
            print("INFO [run%d]: #puffs in segment led vid (%d) > number of puffs in Intan din (%d). Please inspect the intermediate plot for correctness" % (run_num, len(puf_onset_frames_segment), n_puffs_in_seg))
            # option 1: take the n_puffs_in_seg instances with the largest sync_signal values
            # This is because usually the undesirable glitches have sharp changes (i.e. sharper intensity drop and therefore smaller signal)
            # puf_onset_frames_ledbryt = sync_signals[puf_onset_frames_segment]
            # puf_onset_instance_inds = np.argsort(-puf_onset_frames_ledbryt)[:n_puffs_in_seg]  # sort by the sync signal value
            # option 2: take the first n_puffs_in_seg instances
            # puf_onset_instance_inds = np.arange(n_puffs_in_seg)  # take the first n_puffs_in_seg instances
            # puf_onset_frames_segment = np.sort(puf_onset_frames_segment[puf_onset_instance_inds])
            # option 3 (current): do nothing and manually select afterwards.
        elif len(puf_onset_frames_segment)<n_puffs_in_seg:
            bad_runs.append(run_num)
            print("BAD PARSING [run%d]: #puffs in segment led vid (%d) < number of puffs in Intan din (%d). Please inspect the intermediate plot for correctness" % (run_num, len(puf_onset_frames_segment), n_puffs_in_seg))
        plt.figure()
        plt.plot(sync_signals, color="k", linewidth=1)
        plt.axhline(sync_th, color='orange', linestyle='--', linewidth=1)
        ymin, ymax = sync_signals.min(), sync_signals.max()
        plt.vlines(puf_onset_frames_segment, ymin=ymin, ymax=ymax, color='g', linestyle='--', label='Puff onsets', linewidth=0.7)
        # plt.vlines(din_onset_inds_frame, ymin=ymin, ymax=ymax, color='g', linestyle='--', label='Puff onsets', linewidth=0.7)
        plt.title("Sync signal for segment %s"%(seg_name))
        plt.xlabel("Frame index")
        plt.ylabel("Sync signal (mean pixel value in ROI)")
        plt.ylim(ymin, ymax)
        plt.savefig(os.path.join(ouput_dir_thisrun, "tmp_plsdelete_sync_signal.png"))
        plt.close()

        plt.figure()
        t_ephys = np.arange(puf_series_np.shape[0])/30000
        plt.plot(t_ephys, puf_series_np, color="k", linewidth=1)
        ymin, ymax = plt.gca().get_ylim()
        plt.vlines(puf_onset_inds_ephys/30000, ymin=ymin, ymax=ymax, color='g', linestyle='--', label='DIN onsets', linewidth=0.7)
        plt.xlabel("Time (seconds)")
        plt.ylabel("DIN")
        plt.ylim(ymin, ymax)
        plt.savefig(os.path.join(ouput_dir_thisrun, "tmp_plsdelete_ephys_puffdin.png"))
        # plt.close()
        plt.show()
        # continue
        # #assert len(puf_onset_frames_segment)==n_puffs_in_seg, "Number of puffs in segment (%d) does not match the number of puffs in Intan din (%d)" % (len(puf_onset_frames_segment), n_puffs_in_seg)
        parse_videos_one_segment(
            seg_vid_dir, puf_onset_frames_segment, frames_before, frames_after, 
            add_marker=add_marker, outputdir=vids_dir_thisrun
        )
    with open(os.path.join(output_dirname, "npuffs_by_run.json"), "w") as f:
        json.dump(npuffs_by_seg, f, indent=4)
    if len(bad_runs)>0:
        print("Please redo the following runs (bad parsing):", bad_runs)
    # else:
    #     print("All set. Please manually review all parsed putative events, mark the actual airpuffs with a `good.txt` file and then go to step 2.")

if __name__ == "__main__":
    animl_id = "FS58"
    exp_datestr = "20261005"
    exp_raw_dir = "/media/xlsmb2/xl_spinal_cord_electrode/ap/FOURSHANK58/%s/"%(exp_datestr)
    exp_proc_dir = "/storage/wd_pcie1_4T/spinal_airpuff/proc/%s/%s"%(animl_id, exp_datestr)
    pars_dst_dir = "/storage/wd_pcie1_4T/hannah/airpuffVideoTrials/%s_%s"%(animl_id, exp_datestr)
    frames_before = 100
    frames_after  = 300
    add_marker = ADD_MARKER
    parse_videos_one_experiment(exp_raw_dir, exp_proc_dir, pars_dst_dir, frames_before, frames_after, add_marker, run_numbers=RUNNUMS_TO_PROCESS)
