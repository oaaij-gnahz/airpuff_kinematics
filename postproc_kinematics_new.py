import argparse
import os
import re
from collections import OrderedDict
import json

import numpy as np
import pandas as pd
import tqdm
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
# from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
# from matplotlib.collections import LineCollection
# from matplotlib.lines import Line2D
# from matplotlib.colors import TwoSlopeNorm

from postproc_kinematics import (
    FS,
    NFRAMES,
    FRAMES_BEFORE,
    PUF_TIMERAGE_OI_SEC,
    generate_fpath_and_h5paths,
    load_dlc_one_puff,
    plot_keypoints_stickplot_singletrials,
    select_trials_getmask,
)
from utils.dlc_quality import get_dlc_quality_module, quality_dict_to_rowdata
from utils.kinematics_quantification import calculate_excursion, calculate_joint_angle_excursion

LIKELIHOOD_THRESHOLD = 0.9
DLC_BAD_RATIO_THRESHOLD = 0.2
DLC_REVIEW_RATIO_THRESHOLD = 0.1
MAX_INTERPOLATION_GAP_FRAMES = 10
NUM_HEATMAP_BINS = 10


def plot_excursion_heatmap(x_values, y_values, x_label, y_label, output_path):
    valid = np.isfinite(x_values) & np.isfinite(y_values)
    x_values = np.asarray(x_values)[valid]
    y_values = np.asarray(y_values)[valid]

    if x_values.size == 0:
        return

    x_edges = np.linspace(
        np.percentile(x_values, 12.5),
        np.percentile(x_values, 87.5),
        NUM_HEATMAP_BINS + 1,
    )
    y_edges = np.linspace(
        np.percentile(y_values, 12.5),
        np.percentile(y_values, 87.5),
        NUM_HEATMAP_BINS + 1,
    )

    if x_edges[0] == x_edges[-1]:
        padding = max(abs(x_edges[0]) * 0.01, 1.0)
        x_edges = np.linspace(x_edges[0] - padding, x_edges[-1] + padding, NUM_HEATMAP_BINS + 1)
    if y_edges[0] == y_edges[-1]:
        padding = max(abs(y_edges[0]) * 0.01, 1.0)
        y_edges = np.linspace(y_edges[0] - padding, y_edges[-1] + padding, NUM_HEATMAP_BINS + 1)

    plt.figure()
    _, _, _, image = plt.hist2d(
        x_values,
        y_values,
        bins=[x_edges, y_edges],
        cmap="Reds",
    )
    plt.xlabel(x_label, fontdict={"size":18})
    plt.ylabel(y_label, fontdict={"size":18})
    plt.colorbar(image, label="Trial count")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run airpuff kinematics analysis with selectable DLC quality control."
    )
    parser.add_argument(
        "--dlc-method",
        choices=("original", "tooMuchVibe"),
        default="original",
        help="DLC preprocessing implementation.",
    )
    parser.add_argument(
        "--proc-folder",
        default="/storage/wd_pcie1_4T/hannah/airpuffVideoTrials/FS58_20261005/proc_with_angularExcursion",
    )
    parser.add_argument(
        "--vid-folder",
        default="/storage/wd_pcie1_4T/hannah/airpuffVideoTrials/FS58_20261005/alltrials",
    )
    parser.add_argument(
        "--dlc-folder",
        default="/storage/wd_pcie1_4T/hannah/results_AirpuffV2.2DLC/FS58_20261005/shuffle7_20260624",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    quality_module = get_dlc_quality_module(args.dlc_method)

    proc_folder = args.proc_folder
    vid_folder = args.vid_folder
    dlc_folder = args.dlc_folder
    raw_vid_fname_pattern = re.compile(r"^(run[0-9]+_puff[0-9]+)\.mp4$")
    bodyparts = ["Knee", "Ankle", "MTP", "Toe"]
    # Knee is known to be difficult; we still use the data but ignore the likelihood output during quality control
    bp_likelihood_ignore_mask = np.array([True, False, False, False], dtype=bool)

    os.makedirs(proc_folder, exist_ok=True)
    _, dlc_offline_h5paths, trial_idstrs_all = generate_fpath_and_h5paths(
        vid_folder,
        raw_vid_fname_pattern,
        dlc_dir_=dlc_folder,
    )

    keypoints_by_trial_all = []
    dlc_quality_rows = []
    for i_trial, h5_fpath in tqdm.tqdm(
        enumerate(dlc_offline_h5paths), 
        desc="Preprocessing & DLC quality control", 
        total = len(dlc_offline_h5paths)
        ):
        pos_arr, cfd_arr = load_dlc_one_puff(h5_fpath, bodyparts)
        preprocess_args = {}
        if args.dlc_method == "tooMuchVibe":
            preprocess_args["max_interpolation_gap"] = (
                MAX_INTERPOLATION_GAP_FRAMES
            )
        elif args.dlc_method == "original":
            preprocess_args["likelihood_ignore_mask"] = bp_likelihood_ignore_mask

        pos_arr_proc, quality_report = quality_module.preprocess_trial(
            pos_arr,
            cfd_arr,
            likelihood_threshold=LIKELIHOOD_THRESHOLD,
            return_quality=True,
            **preprocess_args,
        )
        keypoints_by_trial_all.append(pos_arr_proc)
        dlc_quality_rows.append(
            quality_dict_to_rowdata(
                quality_report.to_dict(), trial_idstrs_all[i_trial],
                args.dlc_method, bodyparts
            )
        )
    keypoints_by_trial_all = np.stack(keypoints_by_trial_all)
    dlc_quality = pd.DataFrame(dlc_quality_rows)
    dlc_quality["dlc_status"] = "good"
    dlc_quality.loc[
        dlc_quality["bad_fraction_max_by_keypoint"]
        > DLC_REVIEW_RATIO_THRESHOLD,
        "dlc_status",
    ] = "review"
    dlc_quality.loc[
        (
            dlc_quality["low_likelihood_ratio"] > DLC_BAD_RATIO_THRESHOLD
        )
        | (
            dlc_quality["bad_fraction_max_by_keypoint"]
            > DLC_BAD_RATIO_THRESHOLD
        ),
        "dlc_status",
    ] = "bad"
    dlc_quality.to_csv(
        os.path.join(proc_folder, f"dlc_quality_{args.dlc_method}.csv"),
        index=False,
    )

    dlcbad_mask = dlc_quality["dlc_status"].eq("bad").to_numpy()
    print("Bad trials:", np.sum(dlcbad_mask), "/", len(dlcbad_mask))
    # plot_keypoints_stickplot_singletrials(
    #     keypoints_by_trial_all[dlcbad_mask],
    #     bodyparts,
    #     [
    #         trial_idstrs_all[i_trial]
    #         for i_trial in range(len(trial_idstrs_all))
    #         if dlcbad_mask[i_trial]
    #     ],
    #     os.path.join(proc_folder, "keypoints_stickplots_singletrials_dlcbad"),
    #     FS,
    # )

    keypoints_by_trial = keypoints_by_trial_all[~dlcbad_mask]
    trial_idstrs = [
        trial_idstrs_all[i_trial]
        for i_trial in range(len(trial_idstrs_all))
        if not dlcbad_mask[i_trial]
    ]
    timestamps = (np.arange(NFRAMES) - FRAMES_BEFORE) / FS

    # ==========================================================================
    # calculate excursion for quality DLC trial
    # ==========================================================================
    proc_angl_exr_dir = os.path.join(proc_folder, "angular_excursion_stats")
    excursion_timecourses = OrderedDict([
        ("baseline", [-FRAMES_BEFORE/FS, -1/FS]),
        ("poststim", [1/FS, PUF_TIMERAGE_OI_SEC[1]]),
        ("poststim1", [0.05, 0.15]),
        ("poststim2", [0.15, 0.25]),
        ("poststim3", [0.2, 0.3]),
        ("poststim4", [0.3, 0.4]),
        ("poststim5", [0.4, 0.5]),
    ])
    os.makedirs(proc_angl_exr_dir, exist_ok=True)
    f = open(os.path.join(proc_angl_exr_dir, "timecourse_definitions.json"), "w")
    json.dump(excursion_timecourses, f)
    f.close()
    # angl_excursions_bigdict will be nested dict[timecourse_name][stat_name]
    # and each leaf value will be (n_trials, n_bodyparts-2)
    angl_excursions_bigdict = OrderedDict()
    timecourse_names = list(excursion_timecourses.keys())
    for tc, (beg, end) in excursion_timecourses.items():
        angl_excursions_bigdict[tc] = calculate_joint_angle_excursion(
            keypoints_by_trial, timestamps, beg, end
        )
    n_joints_with_angle = len(bodyparts)-2
    joint_angle_names = bodyparts[1:-1]

    # agnle_excursion_dict will be dict of [stat_name] -> data.frame
    # the value is a table where row is trial and columns are 
    #   `trial_idstr` (primary key) and excursion features of each joint
    angl_excursion_dict = OrderedDict()
    angl_excursion_stat_names = list(angl_excursions_bigdict["baseline"].keys())
    for stat_name in angl_excursion_stat_names:
        dict_1stat = {}
        for i_bp, bp in enumerate(joint_angle_names):
            for tc in timecourse_names:
                dict_1stat["%s_%s"%(tc, bp)] = angl_excursions_bigdict[tc][stat_name][:,i_bp]
        dict_1stat["trial_idstr"] = trial_idstrs
        angl_excursion_df = pd.DataFrame(dict_1stat)
        angl_excursion_df.to_csv(os.path.join(proc_angl_exr_dir, "angular_excursion_stats_%s.csv"%(stat_name)))
        angl_excursion_dict[stat_name] = angl_excursion_df

    angl_exr_viz_dir = os.path.join(proc_angl_exr_dir, "viz_trial_distributions_2d")
    os.makedirs(angl_exr_viz_dir, exist_ok=True)
    for stat_name in angl_excursion_stat_names:
        for i_bp, bp in enumerate(joint_angle_names):
            plot_excursion_heatmap(
                angl_excursions_bigdict["baseline"][stat_name][:, i_bp],
                angl_excursions_bigdict["poststim"][stat_name][:, i_bp],
                "Baseline %s (degrees)"%(stat_name),
                "Poststim %s (degrees)"%(stat_name),
                os.path.join(angl_exr_viz_dir, "exrHist_bsl-pos_%s_%s.png"%(stat_name, bp)),
            )

            plot_excursion_heatmap(
                angl_excursions_bigdict["poststim1"][stat_name][:, i_bp],
                angl_excursions_bigdict["poststim2"][stat_name][:, i_bp],
                "[50 - 150ms] %s (degrees)"%(stat_name),
                "[150 - 250ms] %s (degrees)"%(stat_name),
                os.path.join(angl_exr_viz_dir, "exrHist_early-late_%s_%s.png"%(stat_name, bp)),
            )
            
            plt.figure()
            plt.scatter(
                angl_excursions_bigdict["baseline"][stat_name][:, i_bp],
                angl_excursions_bigdict["poststim"][stat_name][:, i_bp],
                s=1, color="k"
            )
            plt.xlabel("Baseline %s (degrees)"%(stat_name), fontdict={"size":18})
            plt.ylabel("Poststim %s (degrees)"%(stat_name), fontdict={"size":18})
            plt.tight_layout()
            plt.savefig(os.path.join(angl_exr_viz_dir, "exrScat_bsl-pos_%s_%s.png"%(stat_name, bp)))
            plt.close()

            plt.figure()
            plt.scatter(
                angl_excursions_bigdict["poststim1"][stat_name][:, i_bp],
                angl_excursions_bigdict["poststim2"][stat_name][:, i_bp],
                s=1, color="k"
            )
            plt.xlabel("[50 - 150ms] %s (degrees)"%(stat_name), fontdict={"size":18})
            plt.ylabel("[150 - 250ms] %s (degrees)"%(stat_name), fontdict={"size":18})
            plt.tight_layout()
            plt.savefig(os.path.join(angl_exr_viz_dir, "exrScat_early-late_%s_%s.png"%(stat_name, bp)))
            plt.close()
    
    # ==========================================================================
    # calculate excursion for quality DLC trial
    # ==========================================================================
    baseline_excursions = calculate_excursion(keypoints_by_trial, timestamps, -FRAMES_BEFORE/FS, -1/FS)
    poststim_excursions = calculate_excursion(keypoints_by_trial, timestamps, 1/FS, PUF_TIMERAGE_OI_SEC[1])
    poststim_excursions1 = calculate_excursion(keypoints_by_trial, timestamps, 0.05, 0.15)
    poststim_excursions2 = calculate_excursion(keypoints_by_trial, timestamps, 0.15, 0.25)
    poststim_excursions3 = calculate_excursion(keypoints_by_trial, timestamps, 0.2, 0.3)
    poststim_excursions4 = calculate_excursion(keypoints_by_trial, timestamps, 0.3, 0.4)
    poststim_excursions5 = calculate_excursion(keypoints_by_trial, timestamps, 0.4, 0.5)

    proc_excursion_folder = os.path.join(proc_folder, "excursion_stats")
    os.makedirs(proc_excursion_folder, exist_ok=True)
    excursion_dict = {}
    excursion_dict["trial_idstr"] = trial_idstrs
    for i_bp, bp in enumerate(bodyparts):
        excursion_dict["baseline_%s"%(bp)] = baseline_excursions[:,i_bp]
        excursion_dict["poststim_%s"%(bp)] = poststim_excursions[:,i_bp]
        excursion_dict["poststim1_%s"%(bp)] = poststim_excursions1[:,i_bp]
        excursion_dict["poststim2_%s"%(bp)] = poststim_excursions2[:,i_bp]
        excursion_dict["poststim3_%s"%(bp)] = poststim_excursions3[:,i_bp]
        excursion_dict["poststim4_%s"%(bp)] = poststim_excursions4[:,i_bp]
        excursion_dict["poststim5_%s"%(bp)] = poststim_excursions5[:,i_bp]
    # column_names = ["trial_idstr"]
    # for bp in bodyparts:
    #     column_names += [
    #         "baseline_%s"%(bp), , "poststim1_%s"%(bp),
    #         "poststim2_%s"%(bp), "poststim3_%s"%(bp),  "poststim4_%s"%(bp),
    #         "poststim5_%s"%(bp)
    #     ]
    excursion_df = pd.DataFrame(excursion_dict)
    excursion_df.to_csv(os.path.join(proc_excursion_folder, "excursion_stats_keypoint.csv"))
    # for i_bp, bp in enumerate(bodyparts):
    #     plot_excursion_heatmap(
    #         baseline_excursions[:, i_bp],
    #         poststim_excursions[:, i_bp],
    #         "Baseline excursion (px)",
    #         "Poststim excursion (px)",
    #         os.path.join(proc_excursion_folder, "keypoints_excursionHeatmap_bslVsPos_%s.png"%(bp)),
    #     )

    #     plot_excursion_heatmap(
    #         poststim_excursions1[:, i_bp],
    #         poststim_excursions2[:, i_bp],
    #         "Excursion [50 - 150ms] (px)",
    #         "Excursion [150 - 250ms] (px)",
    #         os.path.join(proc_excursion_folder, "keypoints_excursionHeatmap_earlyVsLate_%s.png"%(bp)),
    #     )


    #     plt.figure()
    #     plt.scatter(baseline_excursions[:, i_bp], poststim_excursions[:, i_bp], s=1, color="k")
    #     plt.xlabel("Baseline excursion (px)", fontdict={"size":18})
    #     plt.ylabel("Poststim excursion (px))", fontdict={"size":18})
    #     plt.tight_layout()
    #     plt.savefig(os.path.join(proc_excursion_folder, "keypoints_excursions_bslVsPos_%s.png"%(bp)))
    #     plt.close()

    #     plt.figure()
    #     plt.scatter(poststim_excursions1[:, i_bp], poststim_excursions2[:, i_bp], s=1, color="k")
    #     plt.xlabel("Excursion [0 - 100ms] (px)", fontdict={"size":18})
    #     plt.ylabel("Excursion [100 - 200ms] (px)", fontdict={"size":18})
    #     plt.tight_layout()
    #     plt.savefig(os.path.join(proc_excursion_folder, "keypoints_excursions_earlyVsLate_%s.png"%(bp)))
    #     plt.close()
    
    
    
    # ==========================================================================
    # further filter trials based on baseline activity
    # ==========================================================================

    # trials_mask = select_trials_getmask(keypoints_by_trial, timestamps)
    # plot_keypoints_stickplot_singletrials(
    #     keypoints_by_trial[~trials_mask],
    #     bodyparts,
    #     [
    #         trial_idstrs[i_trial]
    #         for i_trial in range(len(trial_idstrs))
    #         if not trials_mask[i_trial]
    #     ],
    #     os.path.join(proc_folder, "keypoints_stickplots_singletrials_bhvbad"),
    #     FS,
    # )

    # keypoints_by_trial = keypoints_by_trial[trials_mask]
    # trial_idstrs = [
    #     trial_idstrs[i_trial]
    #     for i_trial in range(len(trial_idstrs))
    #     if trials_mask[i_trial]
    # ]
    # plot_keypoints_stickplot_singletrials(
    #     keypoints_by_trial,
    #     bodyparts,
    #     trial_idstrs,
    #     os.path.join(proc_folder, "keypoints_stickplots_singletrials_good"),
    #     FS,
    # )

    txtpath = os.path.join(proc_folder, "good_trialnames.txt")
    with open(txtpath, "w", encoding="utf-8") as ftxt:
        ftxt.writelines(f"{trial_name}\n" for trial_name in trial_idstrs)


if __name__ == "__main__":
    main()
