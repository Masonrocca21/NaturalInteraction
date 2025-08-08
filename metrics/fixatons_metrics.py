import multimatch_gaze as mmg
import numpy as np
import pandas as pd

from .scan_match import ScanMatch


def scanMatch_metric(
    s1, s2, stimulus_width, stimulus_height, Xbin=14, Ybin=8, TempBin=50
):

    if s1.shape[1] > 2 and s2.shape[1] > 2:
        tb = TempBin
        diff1 = (s1[:, 3] - s1[:, 2]) * 1000.0
        s1 = np.hstack(
            [s1[:, 0].reshape(-1, 1), s1[:, 1].reshape(-1, 1), diff1.reshape(-1, 1)]
        )
        diff2 = (s2[:, 3] - s2[:, 2]) * 1000.0
        s2 = np.hstack(
            [s2[:, 0].reshape(-1, 1), s2[:, 1].reshape(-1, 1), diff2.reshape(-1, 1)]
        )

    elif s1.shape[1] == 2 and s2.shape[1] == 2:
        tb = 0.0
    else:
        raise ValueError(
            "Scanpaths should be arrays of shape [nfix,2] or [nfix,4]! Columns are assumed to be x,y fixations coordinates and, eventually, their start and end times (seconds)"
        )

    matchObject = ScanMatch(
        Xres=stimulus_width, Yres=stimulus_height, Xbin=Xbin, Ybin=Ybin, TempBin=tb
    )
    seq1 = matchObject.fixationToSequence(s1).astype(int)
    seq2 = matchObject.fixationToSequence(s2).astype(int)

    (score, _, _) = matchObject.match(seq1, seq2)

    return score


""" MultiMatch. The MultiMatch method is a vector-based, multi-dimensional approach to compute scan path similarity.
    It was originally proposed by Jarodzka, Holmqvist & Nyström (2010) and originally implemented as a Matlab toolbox by Dewhursts and colleagues (2012).
    Requires the multimatch-gaze python package (https://multimatch.readthedocs.io/en/latest/index.html)"""


def multiMatch_metric(s1, s2, stimulus_width, stimulus_height):

    assert (
        s1.shape[1] > 2 and s2.shape[1] > 2
    ), "Scanpaths should be arrays of shape [nfix,4] to compute MultiMatch! Columns are assumed to be x,y fixations coordinates and their their start and end times (seconds), resepectively"

    diff1 = (s1[:, 3] - s1[:, 2]) * 1000.0
    ss1 = np.hstack(
        [s1[:, 0].reshape(-1, 1), s1[:, 1].reshape(-1, 1), diff1.reshape(-1, 1)]
    )
    diff2 = (s2[:, 3] - s2[:, 2]) * 1000.0
    ss2 = np.hstack(
        [s2[:, 0].reshape(-1, 1), s2[:, 1].reshape(-1, 1), diff2.reshape(-1, 1)]
    )

    scan1_pd = pd.DataFrame(
        {"start_x": ss1[:, 0], "start_y": ss1[:, 1], "duration": ss1[:, 2]}
    )
    scan2_pd = pd.DataFrame(
        {"start_x": ss2[:, 0], "start_y": ss2[:, 1], "duration": ss2[:, 2]}
    )

    mm_scores = mmg.docomparison(
        scan1_pd.to_records(),
        scan2_pd.to_records(),
        screensize=[stimulus_width, stimulus_height],
    )

    return mm_scores
