import os
import deeplabcut

# DLC_PATH = "/storage/wd_pcie1_4T/Luis Data/dlc_projects/airpuff_20250315/air_puff-spinalcord-2025-03-15/config.yaml"

# for unshaved animal (if used on shaved animal, knee detection would be bad)
DLC_PATH = "/storage/wd_pcie1_4T/spinal_airpuff_EBL/airpuff_dlc_20250523/air_puff-spinalcord-2025-03-15/config.yaml"

vidfolder = "/storage/wd_pcie1_4T/spinal_airpuff_EBL/raw/EBL27/20250711/all_excerpted_raw_videos"
# vidfolder = "/storage/wd_pcie1_4T/spinal_airpuff_EBL/raw/EBL28/20250722/all_excerpted_raw_videos"
# vidfolder = "/storage/wd_pcie1_4T/spinal_airpuff_EBL/raw/EBL25/20250606/all_excerpted_raw_videos"
# vidfolder = "/storage/wd_pcie1_4T/spinal_airpuff_EBL/raw/EBL22/20250418/all_excerpted_videos"
VID_EXTENSION = ".mp4"

video_paths = []
vid_dir = vidfolder
cfg_path = DLC_PATH

for rootdir, dirs, files in os.walk(vid_dir):
    # print(rootdir, "\n", dirs, "\n", files, "\n\n\n")
    avifiles = list(filter(lambda x: x.endswith(VID_EXTENSION), files))
    video_paths.extend([os.path.join(rootdir, x) for x in avifiles])

deeplabcut.analyze_videos(cfg_path, video_paths, save_as_csv=True)

deeplabcut.create_labeled_video(cfg_path, video_paths[::10], pcutoff=0.0, )
