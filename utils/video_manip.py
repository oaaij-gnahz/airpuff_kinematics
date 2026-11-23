import cv2
import os
import numpy as np

def _lazy_read_videos_in_folder(foldername, suffix):
    videofiles = sorted(list(filter(
        lambda x: x.endswith(suffix), os.listdir(foldername)
    ))) # sort by filename
    videofiles_full = list(map(
        lambda x: os.path.join(foldername, x), videofiles
    ))
    videos = []
    frame_counts = []
    frame_rate  = None
    frame_width = None
    frame_height = None
    for vf in videofiles_full:
        cap = cv2.VideoCapture(vf)
        if not cap.isOpened():
            raise ValueError("Cannot open file %s"%(vf))
        videos.append(cap)
        
        this_fps = cap.get(cv2.CAP_PROP_FPS)
        if frame_rate is None:
            frame_rate = this_fps
        elif frame_rate != this_fps:
            raise AssertionError("Frame rate not consistent")
        
        this_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        if frame_width is None:
            frame_width = this_width
        elif frame_width != this_width:
            raise AssertionError("Frame width not consistent")
        
        this_height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if frame_height is None:
            frame_height = this_height
        elif frame_height != this_height:
            raise AssertionError("Frame height not consistent")

        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count == 0:
            print("WANRING: cannot get frame count for video; manually counting (slow)")
            while True:
                success = cap.grab()
                if not success:
                    break
                frame_count += 1
        frame_counts.append(frame_count)

        print(vf)
        print(frame_count)

    return videos, frame_counts, frame_rate, (int(frame_width), int(frame_height)), videofiles_full

class FrameSeriesContainer():
    """
    Helper class that has the same interface as VideoWriter; but essentially
        simply store frames as list of ndarrays
    """
    def __init__(self, *args, **kwargs):
        self.list_ = []
    def write(self, frame_):
        self.list_.append(frame_)
    def release(self):
        pass # DO NOTHING

class VideoFolder():
    def __init__(self, foldername, suffix="avi"):
        caps, frame_counts, frame_rate, frame_size, vidpaths = _lazy_read_videos_in_folder(foldername, suffix)
        self.caps = caps
        self.vidpaths = vidpaths
        frame_counts_0 = [0] + frame_counts
        self.frame_counts_exsum = np.cumsum(frame_counts_0)
        self.frame_counts = frame_counts
        self.frame_rate = frame_rate
        self.frame_size = frame_size
        print("VideoFolder -", foldername)
        print("VideoFolder - Frame size:", self.frame_size)
        print("VideoFolder - Frame counts:", self.frame_counts)
    
    def __del__(self):
        for cap in self.caps:
            cap.release()

    def get_frame(self, frame_idx):
        # COPILOT taught me about np.searchsorted
        video_idx = np.searchsorted(self.frame_counts_exsum, frame_idx, side="right")-1
        rel_frame_idx = frame_idx - self.frame_counts_exsum[video_idx]
        self.caps[video_idx].set(cv2.CAP_PROP_POS_FRAMES, rel_frame_idx)
        r, frame = self.caps[video_idx].read()
        if not r:
            raise AssertionError("Video reading error")
        return frame
    
    def export_continous_frames(self, frame_ibeg, frame_iend, export_path):
        """ Include both `frame_ibeg` and `frame_iend`"""
        if frame_ibeg < 0 or frame_iend >= self.frame_counts_exsum[-1] or frame_ibeg > frame_iend:
            raise ValueError("Invalid frame range [%d, %d] for a video with %d frames in total"%(frame_ibeg, frame_iend, self.frame_counts_exsum[-1]))
        video_ibeg = np.searchsorted(self.frame_counts_exsum, frame_ibeg, side="right")-1
        video_iend = np.searchsorted(self.frame_counts_exsum, frame_iend, side="right")-1
        if export_path is not None:
            dest = cv2.VideoWriter(export_path, cv2.VideoWriter_fourcc(*'mp4v'), self.frame_rate, self.frame_size)
        else:
            dest = FrameSeriesContainer()
        if video_ibeg == video_iend:
            rel_frame_ibeg = frame_ibeg - self.frame_counts_exsum[video_ibeg]
            rel_frame_iend = frame_iend - self.frame_counts_exsum[video_iend]
            self.caps[video_ibeg].set(cv2.CAP_PROP_POS_FRAMES, rel_frame_ibeg)
            for i in range(rel_frame_iend - rel_frame_ibeg+1):
                r, frame = self.caps[video_ibeg].read()
                if not r:
                    raise AssertionError("Video reading error")
                dest.write(frame)
            dest.release()
            if export_path is not None:
                return
            else:
                return dest.list_
        # Now the frames are from different videos
        # First video
        rel_frame_ibeg = frame_ibeg - self.frame_counts_exsum[video_ibeg]
        self.caps[video_ibeg].set(cv2.CAP_PROP_POS_FRAMES, rel_frame_ibeg)
        for i_frame in range(rel_frame_ibeg, self.frame_counts[video_ibeg]):
            r, frame = self.caps[video_ibeg].read()
            if not r:
                raise AssertionError("Video reading error")
            dest.write(frame)
        # Middle videos (could be empty)
        for video_id in range(video_ibeg+1, video_iend):
            self.caps[video_id].set(cv2.CAP_PROP_POS_FRAMES, 0)
            for i_frame in range(self.frame_counts[video_id]):
                r, frame = self.caps[video_id].read()
                if not r:
                    raise AssertionError("Video reading error")
                dest.write(frame)
        # Last video
        rel_frame_iend = frame_iend - self.frame_counts_exsum[video_iend]
        self.caps[video_iend].set(cv2.CAP_PROP_POS_FRAMES, 0)
        for i_frame in range(rel_frame_iend+1):
            r, frame = self.caps[video_iend].read()
            if not r:
                raise AssertionError("Video reading error")
            dest.write(frame)
        dest.release()
        if export_path is None:
            return dest.list_
        # TODO stack stim video with some marker for stim onset

    def map_frames(self, frame_ibeg, frame_iend, func):
        """ Map a function to a range of frames, return a list of results.
            Include both `frame_ibeg` and `frame_iend`.
        """
        video_ibeg = np.searchsorted(self.frame_counts_exsum, frame_ibeg, side="right")-1
        video_iend = np.searchsorted(self.frame_counts_exsum, frame_iend, side="right")-1
        res_list = []
        if (video_ibeg < 0) or (video_ibeg >= len(self.caps)):
            print(f"INFO: Reading {frame_ibeg} to {frame_iend}.")
            print("INFO: frame_counts_exsum:", self.frame_counts_exsum)
            raise ValueError("Video index %d is bad for folder with %d videos" % (video_ibeg, len(self.caps)))
        if video_ibeg == video_iend:
            rel_frame_ibeg = frame_ibeg - self.frame_counts_exsum[video_ibeg]
            rel_frame_iend = frame_iend - self.frame_counts_exsum[video_iend]
            self.caps[video_ibeg].set(cv2.CAP_PROP_POS_FRAMES, rel_frame_ibeg)
            for i in range(rel_frame_iend - rel_frame_ibeg+1):
                r, frame = self.caps[video_ibeg].read()
                if not r:
                    raise AssertionError("Video reading error")
                res_list.append(func(frame))
            return res_list
        # Now the frames are from different videos
        # First video
        rel_frame_ibeg = frame_ibeg - self.frame_counts_exsum[video_ibeg]
        self.caps[video_ibeg].set(cv2.CAP_PROP_POS_FRAMES, rel_frame_ibeg)
        for i_frame in range(rel_frame_ibeg, self.frame_counts[video_ibeg]):
            r, frame = self.caps[video_ibeg].read()
            if not r:
                raise AssertionError("Video reading error")
            res_list.append(func(frame))
        # Middle videos (could be empty)
        for video_id in range(video_ibeg+1, video_iend):
            self.caps[video_id].set(cv2.CAP_PROP_POS_FRAMES, 0)
            for i_frame in range(self.frame_counts[video_id]):
                r, frame = self.caps[video_id].read()
                if not r:
                    raise AssertionError("Video reading error")
                res_list.append(func(frame))
        # Last video
        rel_frame_iend = frame_iend - self.frame_counts_exsum[video_iend]
        self.caps[video_iend].set(cv2.CAP_PROP_POS_FRAMES, 0)
        for i_frame in range(rel_frame_iend+1):
            r, frame = self.caps[video_iend].read()
            if not r:
                raise AssertionError("Video reading error")
            res_list.append(func(frame))
        return res_list
    