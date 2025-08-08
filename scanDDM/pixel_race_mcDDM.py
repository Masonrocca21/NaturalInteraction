import numpy as np
import torch
from scipy.stats import multivariate_t

from .race_model import RaceModel


def torch_cos(x):
    return (torch.cos(x * 0.069) + 1) / 2


class race_DDM(object):
    """
    Class implementing the multi-choice race-to-threshold model
    """

    def __init__(
        self,
        previous_winning_patch,
        fps,
        downsampled_size,
        apply_feed_forward_inhibition=False,
        threshold=0.6,
        non_decision_time=60,
        noise=0.1,
        kappa=15,
        phi=0.2,
        eta=5,
        device=None,
    ):
        self.device = device
        self.downsampled_size = downsampled_size
        self.num_racers = self.downsampled_size[0] * self.downsampled_size[1]
        self.patches = [
            (i, j)
            for i in range(self.downsampled_size[0])
            for j in range(self.downsampled_size[1])
        ]
        self.num_walks = 10  # number of steps to take for each video frame computation
        self.DDM_sigma = noise
        self.realizations = []
        self.previous_winning_patch = (
            previous_winning_patch  # the racer of the current patch
        )
        self.k = kappa  # kappa, to weight saccades length
        self.fps = fps  # Video frames per second
        self.gaze_fs = fps * self.num_walks
        self.dt = 1 / self.gaze_fs  # DDM racer dt
        self.threshold = threshold
        self.ndt = non_decision_time  # Non Decision Time (ms)
        self.racers = RaceModel(
            self.num_racers,
            self.num_walks,
            self.DDM_sigma,
            self.ndt,
            self.dt,
            self.device,
        )
        self.patch_residence_time = 0.0
        self.is_new_patch = True
        self.phi = phi
        self.eta = eta
        self.apply_ffi = apply_feed_forward_inhibition
        self.starting_points = torch.zeros(self.num_racers, device=self.device)

    def compute_current_RDVs(self, DDM_simul):
        """
        Computes the Relative Decision Values for the racers

        Args:
                DDM_simul: Decision Values for each racer at each time instant

        Returns:
                RDVs: Relative Decision Values for each racer at each time instant
        """

        # Computes the Relative Decision Value for the racers
        if self.apply_ffi:
            # Calculate the max of the other simulations for each racer
            eye_matrix = torch.eye(self.num_racers, device=self.device)[:, :, None]
            masked_simul = torch.where(
                eye_matrix == 1, -float("inf"), DDM_simul[:, None]
            )
            max_others = torch.max(masked_simul, dim=0)[0]
            # Compute the RDVs by subtracting max_others from DDM_simul
            RDVs = DDM_simul - max_others  # Eq. 2 in the paper
        else:
            # Simply return a copy of the DDM_simul array
            RDVs = DDM_simul.clone()

        return RDVs

    def check_event_occurrence(self, RDVs):
        """
        Check if any racer has reached the threshold

        Args:
                RDVs: Relative Decision Values for each racer at each time instant

        Returns:
                win: Boolean tensor indicating if any racer has reached the threshold
                time_win: Time instant at which the first racer reaches the threshold
        """

        # Check if any racer has reached the threshold
        occur = RDVs >= self.threshold
        # Determine winners and their times
        win = occur.any(dim=1).int()
        time_win = torch.where(
            occur,
            torch.arange(occur.shape[1], dtype=torch.float32, device=self.device),
            float("inf"),
        )
        time_win = time_win.min(dim=1)[0]
        return win, time_win

    def compute_values(self, prior_map):
        """
        Compute the values for each patch at each time instant with video frame granularity.
        Parameters:
        -----------
        prior_map : torch.Tensor
                A tensor representing the prior map of the observed patches.
        Returns:
        --------
        torch.Tensor
                A tensor containing the computed values for each patch.
        Notes:
        ------
        - The method calculates the prior of the current observed patch.
        - It computes the saccades amplitude map using a Cauchy distribution.
        - It computes the saccades direction map based on the difference between patches and the previous winning patch.
        - The final value map is computed by combining the prior map, amplitude map, and direction map.
        - Values are normalized and adjusted based on the current prior.
        - Values below a small threshold (eps) are set to negative infinity.
        """

        # Prior of the current observed patch
        curr_prior = prior_map[self.previous_winning_patch]  # prior values (V_p)

        # Gazing function (Psi)
        # Computing saccades amplitude map
        hw_ratio = max(self.downsampled_size) / min(self.downsampled_size)
        if self.downsampled_size[0] > self.downsampled_size[1]:
            kx = self.k * hw_ratio
            ky = self.k
        else:
            kx = self.k
            ky = self.k * hw_ratio
        rv = multivariate_t(
            self.previous_winning_patch, [[kx, 0], [0, ky]], df=1
        )  # Cauchy Distribution
        ampl_map = rv.pdf(self.patches).reshape(
            prior_map.shape
        )  # Probability density function of the Cauchy distribution
        ampl_map /= np.max(ampl_map)  # Normalization
        ampl_map = torch.tensor(ampl_map, device=self.device)  # A in Eq. 4 in the paper

        # Computing saccades direction map
        patches = torch.tensor(
            self.patches, dtype=torch.float32, device=self.device
        )  # Patches to tensor
        diff = patches - torch.tensor(
            self.previous_winning_patch, dtype=torch.float32, device=self.device
        )
        directions = torch.rad2deg(torch.atan2(diff[:, 1], diff[:, 0]) + np.pi) - 180
        sac_dirs = torch_cos(directions)
        dir_map = torch.zeros_like(prior_map, dtype=torch.float32, device=self.device)
        patch_coords = patches.long()
        dir_map[patch_coords[:, 0], patch_coords[:, 1]] = (
            sac_dirs  # D in Eq. 4 in the paper
        )

        # Value map
        values = prior_map * ampl_map * dir_map  # Eq. 4 in the paper
        values /= torch.max(values)

        values = (
            self.eta * values / (1 + torch.log2(1 + curr_prior))
        )  # Eq. 3 in the paper
        eps = 1e-3
        values[values <= eps] = -float("inf")

        return values  # relative values (nu_p)

    def simulate_race(self, prior_map):
        """
        Simulates a multi-alternative race-to-threshold model for a given prior map.
        Parameters:
        -----------
        prior_map : torch.Tensor
                The prior map used to compute values for the race model.
        Returns:
        --------
        winning_patch : tuple
                The patch that wins the race, represented as a tuple. If no racer has reached the threshold, returns (None, None).
        prev_fix_duration : float or None
                The duration of the previous fixation in seconds. If no racer has reached the threshold, returns None.
        realizations : list
                A list of realizations of the race model's decision variable (RDV) over time.
        winning_value : float or None
                The value corresponding to the winning racer. If no racer has reached the threshold, returns None.
        """

        # Multi-alternative race-to-threshold model
        if self.is_new_patch:
            self.values = self.compute_values(prior_map)
            self.is_new_patch = False

        self.patch_residence_time += 1 / self.fps

        vals = self.values.reshape(-1)

        # Simulate each racer
        DDM_simul = self.racers.DDM_simulate(self.starting_points, vals)
        self.starting_points = DDM_simul[:, -1]

        RDVs = self.compute_current_RDVs(DDM_simul)
        self.realizations.append(RDVs)
        RDVs_a = torch.hstack(self.realizations)
        win, times_at_win = self.check_event_occurrence(
            RDVs_a
        )  # Check if any racer has reached the threshold

        if win.any():
            # Some racer reached the threshold
            min_time = torch.min(times_at_win)
            prev_fix_duration = min_time / self.gaze_fs  # In seconds
            prev_fix_duration = prev_fix_duration.cpu().detach().numpy()
            rdvs_at_win = RDVs_a[:, int(min_time)]

            # The winner patch is the one with the highest RDV at the winner time
            winning_index = torch.argmax(rdvs_at_win).item()
            winning_patch = self.patches[winning_index]

            # This is useless as in scanDDM a new race_DDM instance is created in the next cycle
            self.starting_points.fill_(0)  # Reset starting points
            self.realizations.clear()
            self.racers = RaceModel(
                self.num_racers,
                self.num_walks,
                self.DDM_sigma,
                self.ndt,
                self.dt,
                self.device,
            )
        else:  # Keep simulating in the next cycle
            winning_patch = (None, None)
            prev_fix_duration = None

        return winning_patch, prev_fix_duration, self.realizations
