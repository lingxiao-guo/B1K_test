import logging
import pandas as pd
import torch as th
from omnigibson.learning.utils.array_tensor_utils import torch_to_numpy
from omnigibson.learning.utils.network_utils import WebsocketClientPolicy
from typing import Optional


__all__ = [
    "LocalPolicy",
    "WebsocketPolicy",
    "ReplayPolicy",
]


class LocalPolicy:
    """
    Local policy that directly queries action from policy,
        outputs zero delta action if policy is None.
    """

    def __init__(self, *args, action_dim: Optional[int] = None, **kwargs) -> None:
        self.policy = None  # To be set later
        self.action_dim = action_dim

    def act(self, obs: dict) -> th.Tensor:
        return self.forward(obs)

    def forward(self, obs: dict, *args, **kwargs) -> th.Tensor:
        """
        Directly return a zero action tensor of the specified action dimension.
        """
        if self.policy is not None:
            return self.policy.act(obs).detach().cpu()
        else:
            assert self.action_dim is not None
            return th.zeros(self.action_dim, dtype=th.float32)

    def reset(self) -> None:
        if self.policy is not None:
            self.policy.reset()


class WebsocketPolicy:
    """
    Websocket policy for controlling the robot over a websocket connection.
    """

    def __init__(
        self,
        *args,
        host: Optional[str] = None,
        port: Optional[int] = None,
        **kwargs,
    ) -> None:
        logging.info(f"Creating websocket client policy with host: {host}, port: {port}")
        self.policy = WebsocketClientPolicy(host=host, port=port)

    def forward(self, obs: dict, *args, **kwargs) -> th.Tensor:
        # convert observation to numpy
        obs = torch_to_numpy(obs)
        return self.policy.act(obs).detach().cpu()

    def reset(self) -> None:
        self.policy.reset()


class ReplayPolicy:
    """
    Replay policy that loads and replays actions from a demonstration parquet file.
    """

    def __init__(
        self,
        *args,
        demo_path: str,
        action_key: str = "action",
        repeat_last: bool = True,
        control_space: str = "joint",
        **kwargs,
    ) -> None:
        """
        Initialize the replay policy.

        Args:
            demo_path: Path to the parquet file containing demonstration actions
            action_key: Column name in the parquet file containing actions (default: "action")
            repeat_last: If True, repeat the last action when demo ends; if False, output zeros
            control_space: Control space for replay ("joint" for joint-space, "ee_torso" for IK)
        """
        logging.info(f"Loading replay policy from: {demo_path}")

        self.demo_path = demo_path
        self.action_key = action_key
        self.repeat_last = repeat_last
        self.control_space = control_space

        # Load demonstration data
        try:
            df = pd.read_parquet(demo_path)
        except Exception as e:
            raise ValueError(f"Failed to load parquet file from {demo_path}: {e}")

        # Extract actions
        if action_key not in df.columns:
            raise ValueError(f"Action key '{action_key}' not found in parquet file. Available columns: {df.columns.tolist()}")

        # Convert actions to list of torch tensors
        actions_list = df[action_key].tolist()
        if len(actions_list) == 0:
            raise ValueError(f"No actions found in demo file: {demo_path}")

        # Convert to torch tensors
        self.actions = [th.tensor(action, dtype=th.float32) for action in actions_list]
        self.num_actions = len(self.actions)
        self.current_step = 0

        logging.info(f"Loaded {self.num_actions} actions from demo (control_space: {control_space})")

    def forward(self, obs: dict, *args, **kwargs) -> th.Tensor:
        """
        Return the action at the current step and increment the step counter.

        Args:
            obs: Observation dictionary (not used for replay, but required by interface)

        Returns:
            Action tensor for the current timestep
        """
        if self.current_step < self.num_actions:
            # Return action at current step
            action = self.actions[self.current_step]
            self.current_step += 1
            return action
        else:
            # Demo has ended
            if self.repeat_last:
                # Repeat the last action
                return self.actions[-1]
            else:
                # Return zero action
                action_dim = self.actions[0].shape[0]
                return th.zeros(action_dim, dtype=th.float32)

    def reset(self) -> None:
        """
        Reset the step counter to replay from the beginning.
        """
        self.current_step = 0
        logging.debug("ReplayPolicy reset: step counter set to 0")
