"""Partially observable cooperative capture with an explicit capture action."""

from multiprocessing import current_process

import numpy as np


class PredatorPrey:
    n_agents = 6
    n_prey = 4
    size = 10
    sight = 1
    episode_limit = 50
    n_actions = 6
    capture = 5
    moves = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))

    def __init__(self, seed, grid_size=10, miss_penalty=.5, prey_count=4, episode_limit=50):
        self.size = grid_size
        self.miss_penalty = miss_penalty
        self.n_prey = prey_count
        self.episode_limit = episode_limit
        worker = current_process()._identity
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, worker[-1] if worker else 0]))

    def reset(self, seed=None):
        rng = self.rng if seed is None else np.random.default_rng(seed)
        cells = rng.choice(self.size ** 2, self.n_agents + self.n_prey, replace=False)
        positions = [divmod(int(cell), self.size) for cell in cells]
        self.predators = positions[:self.n_agents]
        self.prey = positions[self.n_agents:]
        self.prey_moves = rng.integers(0, len(self.moves), (self.episode_limit, self.n_prey))
        self.steps = 0

    def _inside(self, x, y):
        return 0 <= x < self.size and 0 <= y < self.size

    def get_obs(self):
        # Channels are predator occupancy, prey occupancy and off-board cells.
        grid = np.zeros((self.size + 2, self.size + 2, 3), dtype=np.float32)
        grid[0, :, 2] = grid[-1, :, 2] = grid[:, 0, 2] = grid[:, -1, 2] = 1
        for x, y in self.predators:
            grid[x + 1, y + 1, 0] = 1
        for place in self.prey:
            if place is not None:
                x, y = place
                grid[x + 1, y + 1, 1] = 1
        obs = np.empty((self.n_agents, 29), dtype=np.float32)
        for i, (x, y) in enumerate(self.predators):
            obs[i, :27] = grid[x:x + 3, y:y + 3].reshape(-1)
            obs[i, 27:] = (x / (self.size - 1), y / (self.size - 1))
        return obs

    def get_state(self):
        positions = np.asarray(self.predators + [p if p is not None else (-1, -1) for p in self.prey],
                               dtype=np.float32)
        return np.append(positions.ravel() / (self.size - 1), np.float32(self.steps / self.episode_limit))

    def get_avail_actions(self):
        # Bumping an obstacle leaves the agent in place. Wrong captures are legal.
        return np.ones((self.n_agents, self.n_actions), dtype=np.bool_)

    def step(self, actions):
        occupied = set(self.predators) | set(self.prey)
        proposals = []
        for (x, y), action in zip(self.predators, actions):
            dx, dy = self.moves[action] if action != self.capture else (0, 0)
            target = (x + dx, y + dy)
            proposals.append(target if self._inside(*target) and target not in occupied else (x, y))
        counts = {p: proposals.count(p) for p in set(proposals)}
        self.predators = [target if counts[target] == 1 else origin
                          for origin, target in zip(self.predators, proposals)]

        participants = [[] for _ in self.prey]
        misses = 0
        for (x, y), action in zip(self.predators, actions):
            if action == self.capture:
                adjacent = sorted((p, i) for i, p in enumerate(self.prey)
                                  if p is not None and abs(x - p[0]) + abs(y - p[1]) == 1)
                if adjacent:
                    participants[adjacent[0][1]].append((x, y))
                else:
                    misses += 1
        caught = 0
        for i, pair in enumerate(participants):
            if len(pair) >= 2:
                self.prey[i] = None
                caught += 1
            elif pair:
                misses += 1

        occupied = set(self.predators) | set(self.prey)
        for i, place in enumerate(self.prey):
            if place is not None:
                dx, dy = self.moves[self.prey_moves[self.steps, i]]
                target = (place[0] + dx, place[1] + dy)
                if self._inside(*target) and target not in occupied:
                    occupied.remove(place)
                    occupied.add(target)
                    self.prey[i] = target
        self.steps += 1
        remaining = sum(p is not None for p in self.prey)
        done = remaining == 0 or self.steps == self.episode_limit
        return 10 * caught - self.miss_penalty * misses, done, dict(battle_won=remaining == 0, captured=self.n_prey - remaining)

    def get_env_info(self):
        info = dict(n_agents=self.n_agents, n_actions=self.n_actions, obs_shape=29,
                    state_shape=2 * (self.n_agents + self.n_prey) + 1, episode_limit=self.episode_limit)
        if (self.size, self.miss_penalty) != (10, .5):
            info.update(grid_size=self.size, miss_penalty=self.miss_penalty)
        if self.n_prey != 4:
            info["prey_count"] = self.n_prey
        return info

    def get_stats(self):
        return {}

    def close(self):
        pass


class HeterogeneousPredatorPrey(PredatorPrey):
    """Scouts see farther but only hunters can take the capture action."""

    scouts = (0, 1)
    scout_sight = 3
    observation_side = 7

    def get_obs(self):
        radius = self.scout_sight
        grid = np.zeros((self.size + 2 * radius, self.size + 2 * radius, 4), dtype=np.float32)
        grid[..., 2] = 1
        grid[radius:-radius, radius:-radius, 2] = 0
        grid[..., 3] = 1
        for x, y in self.predators:
            grid[x + radius, y + radius, 0] = 1
        for place in self.prey:
            if place is not None:
                x, y = place
                grid[x + radius, y + radius, 1] = 1
        side = self.observation_side
        obs = np.zeros((self.n_agents, side * side * 4 + 3), dtype=np.float32)
        local = obs[:, :-3].reshape(-1, side, side, 4)
        for i, (x, y) in enumerate(self.predators):
            if i in self.scouts:
                local[i] = grid[x:x + side, y:y + side]
            else:
                local[i, 2:5, 2:5] = grid[x + 2:x + 5, y + 2:y + 5]
            obs[i, -3:] = (i in self.scouts, x / (self.size - 1), y / (self.size - 1))
        return obs

    def get_avail_actions(self):
        legal = super().get_avail_actions()
        legal[list(self.scouts), self.capture] = False
        return legal

    def step(self, actions):
        if any(actions[i] == self.capture for i in self.scouts):
            raise ValueError("Scouts cannot capture")
        return super().step(actions)

    def get_env_info(self):
        return dict(super().get_env_info(), obs_shape=self.observation_side ** 2 * 4 + 3)
