"""
After excerpting putative airpuff videos, 
read manually selected actual puffs, and
put them into a single folder for every run in order to 
be compatible with DLC shenanigans

Original folder structure
--exp_raw_dir
----run1
------good.txt
------videos
-------puff0.mp4
-------puff1.mp4
-------...
----run2
------good.txt
------videos
-------puff0.mp4
-------puff1.mp4
------ ...
---- ...

flattened organization
--target_dir
----run1_puff0.mp4
----run1_puff1.mp4
----run2_puff0.mp4
----...

--OR--

--target_dir
----joint_all_puffs.mp4
"""

import os
import re
import shutil
import json
from collections import OrderedDict

import numpy as np
import cv2
import tqdm

USE_MARKER = False

def flatten_copy_videos(exp_raw_dir, target_dir):
    os.makedirs(target_dir, exist_ok=True)
    rundir_pattern = re.compile("^run[0-9]+$")
    pufvid_pattern = re.compile("^puff[0-9]+\.mp4$")
    for dirname, _, filenames in os.walk(exp_raw_dir):
        dirnameparts = dirname.split(os.sep)
        # print(dirnameparts)
        if USE_MARKER and ("marker" not in dirname):
            continue
        elif not(USE_MARKER) and ("marker" in dirname):
            continue
        subdirname = list(filter(lambda x: rundir_pattern.match(x) is not None, dirnameparts))
        assert len(subdirname)<=1
        # print(subdirname)
        if len(subdirname)==0:
            continue
        subdirname = subdirname[0]
        for filename in filter(lambda x: pufvid_pattern.match(x) is not None, filenames):
            newfname = subdirname+"_"+filename
            # print(os.path.join(dirname, filename))
            # print("   ", os.path.join(target_dir, newfname))
            print(f"Copying {os.path.join(dirname, filename)} to {os.path.join(target_dir, newfname)}")
            shutil.copyfile(os.path.join(dirname, filename), os.path.join(target_dir, newfname))

def join_videos_to_one_file(source_dir, target_path):
    """
    Join all the mp4 files in `source_dir` to a single mp4 file `target_path`
    Vibe coded.
    """
    # Get all the mp4 files in the source directory
    mp4_files = [f for f in os.listdir(source_dir) if f.endswith('.mp4')]
    mp4_files.sort()  # Sort the files to maintain order

    # Create a list of video capture objects
    video_captures = [cv2.VideoCapture(os.path.join(source_dir, f)) for f in mp4_files]

    # Get the width and height of the first video
    width = int(video_captures[0].get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video_captures[0].get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = video_captures[0].get(cv2.CAP_PROP_FPS)

    # Define the codec and create VideoWriter object
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(target_path, fourcc, fps, (width, height))

    for cap in tqdm.tqdm(video_captures, desc="Joining videos"):
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            out.write(frame)
        cap.release()

    out.release()
    print(f"Joined videos into {target_path}")

def select_and_copy_trialvids(parsing_dir, target_dir):
    os.makedirs(target_dir, exist_ok=True)
    rundir_pattern = re.compile("^run[0-9]+$")
    is_run_subdir = lambda d: rundir_pattern.match(d) is not None
    run_subdirs = list(filter(is_run_subdir, os.listdir(parsing_dir)))
    n_runs = len(run_subdirs)
    print("N_runs=%d"%(n_runs))
    # read # puffs per run as a sanity check
    with open(os.path.join(parsing_dir, "npuffs_by_run.json"), "r") as f:
        npuffs_by_run_kraw = json.load(f, object_hook=OrderedDict)
    npuffs_by_run = OrderedDict()
    for kraw, v in npuffs_by_run_kraw.items():
        run_name = list(filter(is_run_subdir, kraw.split(os.path.sep)))
        assert len(run_name) == 1
        run_ind = int(run_name[0][3:]) # run_name[0] is something like "run99"
        npuffs_by_run[run_ind] = v
    vids_subdirname = "parsed_putative_trialvids"
    for i_run in range(1, n_runs+1):
        run_folder = os.path.join(parsing_dir, "run%d"%(i_run))
        vids_folder = os.path.join(run_folder, vids_subdirname)
        # actual_trial_inds = np.loadtxt(os.path.join(run_folder, "good.txt"), dtype=int)
        with open(os.path.join(run_folder, "good.txt"), "r") as f:
            lines = f.readlines()
            lines = [line for line in lines if line != ""]
            actual_trial_inds = [int(line.split(",")[0]) for line in lines]
            actual_trial_inds = np.array(actual_trial_inds, dtype=int)
        if not np.all(np.diff(actual_trial_inds)>0):
            print("WARNING: selected trial indices from run%d/good.txt is not sorted. Program will sort them."%(i_run))
            actual_trial_inds = np.sort(actual_trial_inds)
        okay = (len(actual_trial_inds)==npuffs_by_run[i_run]) or (len(actual_trial_inds)==(npuffs_by_run[i_run]-1))
        print("[Run%d] - got %d trials; Intan indicates %d" % (i_run, len(actual_trial_inds), npuffs_by_run[i_run]))
        if not okay:
            # raise ValueError(
            print(
                "[Run%d] Santiy check failed: Number of selected trials (%d) should equal or be one less than number of trials indicated by Intan (%d)" \
                    % (i_run, len(actual_trial_inds), npuffs_by_run[i_run])
            )
        for i_puff, actual_trial_ind in enumerate(actual_trial_inds):
            src_path = os.path.join(vids_folder, "puff%d.mp4" % (actual_trial_ind))
            dst_path = os.path.join(target_dir, "run%d_puff%d.mp4" % (i_run, i_puff))
            print(f"Copying {src_path} to {dst_path}")
            shutil.copyfile(src_path, dst_path)
    print("Done")



if __name__ == "__main__":
    # exp_raw_dir = "/storage/wd_pcie1_4T/spinal_airpuff_EBL/raw/EBL_FEB19/20250303/harness"
    # target_dir = "/storage/wd_pcie1_4T/spinal_airpuff_EBL/raw/EBL_FEB19/20250303/harness/all_excerpted_videos/"
    # exp_raw_dir = "/storage/wd_pcie1_4T/spinal_airpuff_EBL/raw/EBL22/20250418/"
    # target_dir = "/storage/wd_pcie1_4T/spinal_airpuff_EBL/raw/EBL22/20250418/all_excerpted_raw_videos_marker/"
    # exp_raw_dir = "/storage/wd_pcie1_4T/spinal_airpuff_EBL/raw/EBL25/20250606/"
    # target_dir = "/storage/wd_pcie1_4T/spinal_airpuff_EBL/raw/EBL25/20250606/all_excerpted_raw_videos/"
    # exp_raw_dir = "/storage/wd_pcie1_4T/spinal_airpuff_EBL/raw/EBL28/20250722"
    # target_dir = "/storage/wd_pcie1_4T/spinal_airpuff_EBL/raw/EBL28/20250722/all_excerpted_raw_videos/"
    # parsing_dir = "/storage/wd_pcie1_4T/spinal_airpuff_EBL/raw/FS50/20260408/parsing"
    # target_dir = "/storage/wd_pcie1_4T/spinal_airpuff_EBL/raw/FS50/20260408/parsing/alltrials"
    # parsing_dir = "/storage/wd_pcie1_4T/hannah/airpuffVideoTrials/FS50_20260427"
    # target_dir  = "/storage/wd_pcie1_4T/hannah/airpuffVideoTrials/FS50_20260427/alltrials"
    # parsing_dir = "/storage/wd_pcie1_4T/hannah/airpuffVideoTrials/FS51_20260526"
    # target_dir  = "/storage/wd_pcie1_4T/hannah/airpuffVideoTrials/FS51_20260526/alltrials"
    # parsing_dir = "/storage/wd_pcie1_4T/hannah/airpuffVideoTrials/FS58_20261002"
    # target_dir  = "/storage/wd_pcie1_4T/hannah/airpuffVideoTrials/FS58_20261002/alltrials"
    parsing_dir = "/storage/wd_pcie1_4T/hannah/airpuffVideoTrials/FS58_20261005"
    target_dir  = "/storage/wd_pcie1_4T/hannah/airpuffVideoTrials/FS58_20261005/alltrials"
    select_and_copy_trialvids(parsing_dir, target_dir)
    # target_concat_dir = "/storage/wd_pcie1_4T/spinal_airpuff_EBL/raw/EBL22/20250418/"
    join_videos_to_one_file(target_dir, os.path.join(parsing_dir, "alltrials_concat.mp4"))
