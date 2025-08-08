import torch


class RaceModel(object):
    """Implements the Race Model"""

    def __init__(self, num_racers, num_walks, DDM_sigma, non_decision_time, dt, device):

        self.num_walks = num_walks
        self.DDM_sigma = DDM_sigma
        self.non_decision_time = non_decision_time  # In milliseconds
        self.current_timestamp = 0  # In milliseconds
        self.dt = dt  # Delta time
        self.num_racers = num_racers
        self.device = device

    def DDM_simulate(self, starting_points, values):
        """
        Simulates the Drift Diffusion Model (DDM) for a given set of starting points and values.

        Parameters:
        -----------
        starting_points : torch.Tensor
                A tensor of shape (num_racers,) representing the initial starting points for each racer.
        values : torch.Tensor
                A tensor of shape (num_racers,) representing the drift rates for each racer.

        Returns:
        --------
        torch.Tensor
                A tensor of shape (num_racers, num_walks) representing the simulated evidence accumulation over time for each racer.

        Notes:
        ------
        - The method updates the current timestamp (`self.curr_timestamp`) by adding the total duration of the walks.
        - The increments are calculated only for timestamps greater than the non-decision time (`self.ndt`).
        - The drift rates (`values`) less than the smallest positive float32 value are set to negative infinity to avoid numerical issues.
        - The cumulative sum of increments is computed and added to the starting points to get the final evidence accumulation.
        """

        # Create an array of timestamps
        timestamps = (
            torch.arange(
                self.current_timestamp,
                self.current_timestamp + self.num_walks,
                dtype=torch.float32,
                device=self.device,
            )
            * self.dt
            * 1000
        )

        # Determine where the timestamps are greater than ndt
        mask = timestamps > self.non_decision_time

        # Initialize increments tensor
        increments = torch.zeros(
            [self.num_racers, self.num_walks], dtype=torch.float64, device=self.device
        )

        # Calculate increments only for valid timestamps
        if torch.any(mask):
            # Set drift rates less than the smallest positive float32 value to negative infinity
            values[values < torch.finfo(torch.float32).eps] = -float("inf")

            # Calculate the standard deviation for the increments
            std_dev = torch.sqrt(
                torch.tensor(self.DDM_sigma * self.dt, device=self.device)
            )

            # Generate random noise for the valid timestamps
            noise = torch.randn(
                [self.num_racers, mask.sum().item()], device=self.device
            )

            # Calculate valid increments
            valid_increments = (
                values[:, None] * self.dt + std_dev * noise
            )  # Eq. 1 in the paper
            increments[:, mask] = valid_increments

        # Compute the cumulative sum of increments and add to starting points
        evidence_accumulation = (
            torch.cumsum(increments, dim=1) + starting_points[:, None]
        )

        # Update the current timestamp
        self.current_timestamp += self.num_walks * self.dt * 1000

        return evidence_accumulation
