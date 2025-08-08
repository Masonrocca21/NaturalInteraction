import warnings

import cv2
import numpy as np
import torch
import torchvision.transforms as T

from .pixel_race_mcDDM import race_DDM
from .utils import clamp
from .zs_clip_seg import get_obj_map

warnings.filterwarnings("ignore")


class scanDDM(object):
    def __init__(
        self,
        max_experimet_dur,
        fps,
        task_driven=True,
        apply_feed_forward_inhibition=True,
        threshold=1.0,
        ndt=5,
        noise=0.1,
        kappa=10,
        eta=7,
        device=None,
    ):
        self.DDM_sigma = noise
        self.k = kappa  # kappa, to weight saccades lenght
        self.fps = fps  # Video frames per second
        self.threshold = threshold
        self.ndt = ndt  # Non Decision Time (ms)
        self.eta = eta
        self.apply_feed_forward_inhibition = apply_feed_forward_inhibition
        self.max_exp_dur = max_experimet_dur
        self.task_driven = task_driven
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

    def simulate_scanpaths(
        self,
        n_observers,
        image=None,
        saliency_map=None,
        prompt=None,
        duration=None,
        min_coverage=None,
    ):
        scanpaths = []

        if saliency_map is None:
            assert (
                image is not None
            ), "Please provide an image or a precomputed saliency map"

            # Task driven attention
            assert prompt is not None, "Please provide an item to search as a prompt"

            # Computing Task oriented Saliency
            obj_map = get_obj_map(image, prompt)
            obj_map = torch.tensor(obj_map[None, None, :, :], device=self.device)
            saliency_map = obj_map

        reshaped_saliency = T.Resize(size=15)(saliency_map).squeeze()
        reshaped_saliency = (
            reshaped_saliency / torch.max(reshaped_saliency)
            + torch.finfo(torch.float32).eps
        )

        img_size = saliency_map.squeeze().shape
        duration = duration if duration is not None else self.max_exp_dur
        nFrames = int(self.fps * duration)
        dwnsampled_size = reshaped_saliency.shape
        ratio = np.array(img_size[:2]) / dwnsampled_size
        cov = [[0.5, 0], [0, 0.5]]  # diagonal covariance

        # Simulating Scanpaths
        for observer in range(n_observers):

            mean = (dwnsampled_size[0] // 2, dwnsampled_size[1] // 2)
            y, x = np.random.multivariate_normal(mean, cov, 1)[0]
            current_fixation = (int(y), int(x))

            previous_fixation = (None, None)
            scanpath = [np.array(current_fixation)]
            durations = []
            for iframe in range(nFrames):
                if current_fixation != (None, None):
                    if previous_fixation != current_fixation:
                        race_model = race_DDM(
                            previous_winning_patch=current_fixation,
                            fps=self.fps,
                            downsampled_size=dwnsampled_size,
                            threshold=self.threshold,
                            noise=self.DDM_sigma,
                            kappa=self.k,
                            eta=self.eta,
                            apply_feed_forward_inhibition=self.apply_feed_forward_inhibition,
                            device=self.device,
                        )

                current_fixation, previous_fixation_duration, rls = (
                    race_model.simulate_race(reshaped_saliency)
                )

                if current_fixation != (None, None):
                    scanpath.append(np.array(current_fixation))
                    durations.append(previous_fixation_duration)

                    if (
                        min_coverage is not None
                        and self.get_coverage(
                            scanpath,
                            saliency_map.cpu().detach().numpy().squeeze(),
                            ratio,
                        )
                        > min_coverage
                    ):
                        break

            # Convert scanpath to numpy array
            scanpath_np = np.vstack(scanpath)
            if len(scanpath_np) == 1:
                # If no fixation was made, the only fixation is the first one
                durations = [duration]
            else:
                scanpath_np = scanpath_np[:-1]
            scanpath_np = np.flip(scanpath_np, 1)  # flip x and y (x first, y second)
            durations_np = np.array(durations)

            # Adding noise to the scanpath
            x_noise = np.random.normal(20, 10, len(scanpath_np))
            y_noise = np.random.normal(20, 10, len(scanpath_np))
            scanpath_np[:, 0] = scanpath_np[:, 0] * ratio[1] + x_noise
            scanpath_np[:, 1] = scanpath_np[:, 1] * ratio[0] + y_noise

            # Save scanpath to list
            scanpath_with_durations = np.hstack([scanpath_np, durations_np[:, None]])
            scanpaths.append(scanpath_with_durations)

        return scanpaths, saliency_map.cpu().detach().numpy().squeeze()

    def get_coverage(self, scanpath, prior_map, ratio) -> float:
        scanpath_np = np.vstack(scanpath)
        scanpath_np = scanpath_np[:-1]
        if len(scanpath_np) == 0:
            return 0

        scanpath_np = np.flip(scanpath_np, 1)  # flip x and y (x first, y second)

        x_noise = np.random.normal(20, 10, len(scanpath_np))
        y_noise = np.random.normal(20, 10, len(scanpath_np))
        scanpath_np[:, 0] = scanpath_np[:, 0] * ratio[1] + x_noise
        scanpath_np[:, 1] = scanpath_np[:, 1] * ratio[0] + y_noise

        action_map = np.zeros(prior_map.shape)

        for fixation in scanpath_np:
            x, y = fixation

            x = clamp(x, 0, action_map.shape[1] - 1)
            y = clamp(y, 0, action_map.shape[0] - 1)

            action_map[int(y), int(x)] = 255

        saliency_map = cv2.GaussianBlur(action_map, [0, 0], 30, 30)
        saliency_map = saliency_map / np.max(saliency_map) * 255

        saliency_map /= np.sum(saliency_map)
        prior_map /= np.sum(prior_map)

        return np.sum(np.minimum(saliency_map, prior_map))
