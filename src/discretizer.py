"""Continuous -> discrete grid binning for MountainCar state observations."""

import numpy as np


class StateDiscretizer:
    """Maps a continuous (position, velocity) pair to a discrete state index.

    Evenly spaced threshold arrays are built with np.linspace over the
    MountainCar position range [-1.2, 0.6] and velocity range [-0.07, 0.07].
    np.digitize then turns a continuous state into a tuple of integers that
    indexes rows of the Q-table.
    """

    def __init__(self, pos_bins=20, vel_bins=20,
                 pos_range=(-1.2, 0.6), vel_range=(-0.07, 0.07)):
        self.pos_bins = pos_bins
        self.vel_bins = vel_bins
        self.pos_range = pos_range
        self.vel_range = vel_range

        # pos_bins - 1 thresholds create pos_bins discrete position cells
        self.pos_thresholds = np.linspace(pos_range[0], pos_range[1], pos_bins - 1)
        # vel_bins - 1 thresholds create vel_bins discrete velocity cells
        self.vel_thresholds = np.linspace(vel_range[0], vel_range[1], vel_bins - 1)

    def discretize(self, state):
        """Convert a continuous (position, velocity) pair to a discrete tuple.

        Parameters
        ----------
        state : array-like
            (position, velocity) from the environment observation.

        Returns
        -------
        tuple of int
            (pos_idx, vel_idx), each in [0, n_bins - 1], usable as a Q-table
            row index: q_table[pos_idx][vel_idx].
        """
        pos, vel = state
        pos_idx = int(np.digitize(pos, self.pos_thresholds))
        vel_idx = int(np.digitize(vel, self.vel_thresholds))
        return (pos_idx, vel_idx)