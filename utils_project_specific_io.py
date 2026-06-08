"""
Data file IO utilities that are specific to the storage formats/convention of the project
This project is Airpuff+EMG
"""

import os
import re
from collections import OrderedDict

import numpy as np



def get_triggers(
        din: np.ndarray,
        refractory_period_samples: int = None,
        stable_duration_samples: int = None,
        stable_duration_residency: float = None,
        verbose: bool =False
    ):
    """
    Find rising triggers from a binary digital input data that can potentially flicker.
    Currently only deal with when digital input data can flicker in a short time after stimuli onset (refractory_period_samples)
    But does not dealt with cases where din falsely goes high from staying low.
    Arguments `stable_duration_samples` and `stable_duration_residency` should take care of those in the future.
    Once risen, signal should stay high for at least a `stable_duration_residency` ratio of the next `stable_duration_samples`
    """
    assert din.dtype==int and len(din.shape)==1
    if stable_duration_samples is not None:
        assert stable_duration_residency is not None
        clear_falsehigh = True
    else:
        clear_falsehigh = False
    rising_samples_all = np.where(np.diff(din) > 0)[0] + 1
    n_rs_all = len(rising_samples_all)
    if refractory_period_samples is None:
        return rising_samples_all
    rising_samples_kept = []
    i = 0
    while (i < n_rs_all):
        rising_sample = rising_samples_all[i]
        if clear_falsehigh:
            dtmp = din[rising_sample:(rising_sample+stable_duration_samples)]
            restmp = np.sum(dtmp) / dtmp.shape[0]
            if restmp < stable_duration_residency:
                continue
        rising_samples_kept.append(rising_sample)
        j = i+1
        while ( (j < n_rs_all) and (rising_samples_all[j] < (rising_sample+refractory_period_samples)) ):
            # ignore the rising edges that happen within the refractory period.
            j += 1
        i = j
    
    return np.array(rising_samples_kept)

def segment_dir_is_oi(segment_dir_):
    """
    Test if an airpuff experiment segment is of interest.
    If it is, return the segment name (run%d")
    Otherwise return None.
    """
    partnames = segment_dir_.split(os.sep)
    # print(partnames)
    pattern = re.compile("^run[0-9]+$")
    tmp = list(filter(lambda x: pattern.match(x) is not None, partnames))
    # print("    ", tmp)
    assert len(tmp)<=1
    if len(tmp)==1:
        return tmp[0]
    else:
        return None
    
def get_segment_ranges_samples(segment_start_dict: OrderedDict, key_type="segment_name"):
    """
    Get the range in sample of each segment of interest in the combined NWB file.
    
    Parameters
    ----------
    segment_start_dict : an OrderedDict of the start sample of each segment in the NWB file
        This should be directly read from the associated .json file generated along with the NWB
    
    key_type : str. Specifies what is the key in the returned OrderedDict. 
        "segment_name": use name of segment as key.
        "segment_dir": use full directory of segment as key.
    Returns
    ----------
    segment_oi_range_dict : an OrderedDict of the (begin, end) samples of each segment 
        of interest in the NWB file.
    """
    segment_beg_inds = [v for v in segment_start_dict.values()]
    assert np.all(np.diff(segment_beg_inds)>0), "segment beg sample dict must be sorted by start time"
    segment_end_inds = segment_beg_inds[1:] + [None]
    segment_oi_range_dict = OrderedDict()
    for i_seg, (segment_dir, beg_ind) in enumerate(segment_start_dict.items()):
        segment_name = segment_dir_is_oi(segment_dir)
        if segment_name is None:
            continue
        if key_type=="segment_name":
            segment_key = segment_name
        elif key_type=="segment_dir":
            segment_key = segment_dir
        else:
            raise ValueError("Unrecognized key_type : '%s'"%(key_type))
        segment_oi_range_dict[segment_key] = (beg_ind, segment_end_inds[i_seg])
    return segment_oi_range_dict

