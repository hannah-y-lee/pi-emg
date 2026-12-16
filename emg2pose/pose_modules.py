# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import copy
import os
from collections.abc import Sequence
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn.functional import interpolate

from emg2pose.constants import EMG_SAMPLE_RATE, NUM_JOINTS
from emg2pose.networks import (
    LinearHead,
    McLayerSequentialLSTM,
    SequentialLSTM,
    TdsNetwork,
)
from emg2pose.tram import BaseTramHead
from emg2pose.user_ids import DEFAULT_USER_IDX


def velocity_adaptive_filter(
    data: torch.Tensor,
    betas: torch.Tensor,
    freq: float = 50.0,
) -> torch.Tensor:
    """
    Apply a One-Euro-style adaptive low-pass filter over time.

    Args:
        data: Tensor of shape (N, T), where each row is a time series.
        betas: Tensor of shape (K,), one beta value per filter setting.
        freq: Sampling frequency in Hz for `data`.

    Returns:
        Tensor of shape (K, N, T) with filtered outputs for each beta.
    """
    if data.ndim != 2:
        raise ValueError(f"Expected data shape (N, T); got {tuple(data.shape)}")
    if betas.ndim != 1:
        raise ValueError(f"Expected betas shape (K,); got {tuple(betas.shape)}")
    if data.shape[1] < 1:
        raise ValueError("Expected at least one timestep in data")

    # All non-time axes are filtered in parallel; only time is sequential.
    betas = betas.to(device=data.device, dtype=data.dtype)
    k_betas = betas.shape[0]
    n_series, n_time = data.shape
    out = torch.empty((k_betas, n_series, n_time), dtype=data.dtype, device=data.device)

    x_prev = data[:, 0].unsqueeze(0).expand(k_betas, -1)
    out[:, :, 0] = x_prev
    two_pi_te = 2 * torch.pi / freq

    for t in range(1, n_time):
        x_curr = data[:, t].unsqueeze(0)  # (1, N), broadcasted across betas
        dx = torch.abs(x_curr - x_prev) * freq
        f_c = betas[:, None] * dx + 1e-9
        k = two_pi_te * f_c
        alpha = k / (1.0 + k)
        x_hat = alpha * x_curr + (1.0 - alpha) * x_prev
        out[:, :, t] = x_hat
        x_prev = x_hat

    return out


class BasePoseModule(nn.Module):
    """
    Pose module consisting of a network with a left and right context. Predictions span
    the inputs[left_context : -right_context], and are upsampled to match the sample
    rate of the inputs.
    """

    def __init__(
        self,
        network: nn.Module,
        out_channels: int = 20,
        learn_initial_pos: bool = False,
        initial_pos_init: float = 0.0,
        predict_delta: bool = False,
        concat_ref_pos: bool = False,
        delta_feedback_pos: bool = False,
        tram_head: BaseTramHead | None = None,
        domain_classifier: nn.Module | None = None,
    ):
        super().__init__()
        self._prefix: str = '' # For use with parameter_mode
        self._target_keys: Sequence[str] = () # For use with parameter_mode

        self.network = network
        self.out_channels = out_channels
        self.learn_initial_pos = learn_initial_pos
        if learn_initial_pos:
            self.initial_pos_embedding = nn.Parameter(
                torch.full((self.out_channels,), float(initial_pos_init))
            )

        self.left_context = network.left_context
        self.right_context = network.right_context
        self.joint_angle_norm_enabled = False
        self.register_buffer("joint_angle_mean", None, persistent=True)
        self.register_buffer("joint_angle_std", None, persistent=True)
        self.predict_delta = predict_delta
        if self.predict_delta:
            self.ref_pos_param = nn.Parameter(torch.zeros(NUM_JOINTS))
        self.concat_ref_pos = concat_ref_pos
        self.delta_feedback_pos = delta_feedback_pos

        self.tram_head = tram_head # Needs to accept (x,) and {'user_idx': ..., 'sample_idx': ...}
        if tram_head is not None:
            if learn_initial_pos:
                self.tram_initial_pos_embedding = copy.deepcopy(self.initial_pos_embedding)
            if self.predict_delta:
                self.tram_ref_pos_param = copy.deepcopy(self.ref_pos_param)
        self.domain_classifier = domain_classifier

    def enable_joint_angle_norm(self, enabled: bool = True) -> None:
        self.joint_angle_norm_enabled = bool(enabled)

    def set_joint_angle_stats(
        self, mean: torch.Tensor | list[float], std: torch.Tensor | list[float]
    ) -> None:
        mean_t = torch.as_tensor(mean, dtype=torch.float32)
        std_t = torch.as_tensor(std, dtype=torch.float32)
        std_t = torch.clamp(std_t, min=1e-6)
        self.joint_angle_mean = mean_t
        self.joint_angle_std = std_t

    def _check_joint_angle_stats(self) -> None:
        if self.joint_angle_mean is None or self.joint_angle_std is None:
            raise RuntimeError(
                "Joint angle normalization is enabled but stats are not set."
            )

    def _broadcast_stats(self, angles: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self._check_joint_angle_stats()
        mean = self.joint_angle_mean
        std = self.joint_angle_std
        if mean.ndim != 1:
            mean = mean.view(-1)
            std = std.view(-1)
        if angles.ndim == 1:
            return mean, std
        shape = [1] * angles.ndim
        shape[1] = -1
        return mean.view(*shape), std.view(*shape)

    def _normalize_angles(self, angles: torch.Tensor) -> torch.Tensor:
        if not self.joint_angle_norm_enabled:
            return angles
        mean, std = self._broadcast_stats(angles)
        return (angles - mean) / std

    def _denormalize_angles(self, angles: torch.Tensor) -> torch.Tensor:
        if not self.joint_angle_norm_enabled:
            return angles
        mean, std = self._broadcast_stats(angles)
        return angles * std + mean

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        provide_initial_pos: bool | torch.Tensor,
        initial_pos_dropout_prob: float | torch.Tensor = 0.0,
        reset_decoder_state: bool = False,
        constant_prev_state: bool = False,
        ablate_feedback: bool | torch.Tensor = False,
        task_name: str | None = None,
        pos_for_first_t: bool = False,
        num_position_steps: int | None = None,
        skip_computation: bool = False, # Assign pred_rollout = gt_slice without doing anything else.
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        pred_rollout, gt_slice, mask_slice, aux_data = self._predict_rollout(
            batch=batch,
            provide_initial_pos=provide_initial_pos,
            initial_pos_dropout_prob=initial_pos_dropout_prob,
            reset_decoder_state=reset_decoder_state,
            constant_prev_state=constant_prev_state,
            ablate_feedback=ablate_feedback,
            task_name=task_name,
            pos_for_first_t=pos_for_first_t,
            num_position_steps=num_position_steps,
            skip_computation=skip_computation,
        )

        # Match the sample rate of the predictions to that of the joint angles
        n_time = gt_slice.shape[-1]
        pred = self.align_predictions(pred_rollout, n_time)
        mask_slice = self.align_mask(mask_slice, n_time)
        pred = self._denormalize_angles(pred)

        # print(f'{pred.shape = }, {gt_slice.shape = }, {mask_slice.shape = }')
        return pred, gt_slice, mask_slice, aux_data

    def __getattr__(self, name: str):
        # Prevent infinite recursion when looking up internal private attributes
        if name.startswith("_"):
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")
        prefix = self.__getattribute__("_prefix")
        full_name = (prefix + name) if name in self._target_keys else name
        try:
            return super().__getattr__(full_name)
        except AttributeError:
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute '{name}' (resolved to '{full_name}')"
            )

    @contextmanager
    def parameter_mode(self, prefix: str, target_keys: Sequence[str] = ()):
        """prefix should include trailing underscore."""
        old_prefix = self._prefix
        old_target_keys = self._target_keys
        self._prefix = prefix
        self._target_keys = target_keys
        try:
            yield self
        finally:
            self._prefix = old_prefix
            self._target_keys = old_target_keys

    def _predict_rollout(
        self,
        batch: dict[str, torch.Tensor],
        provide_initial_pos: bool | torch.Tensor,
        initial_pos_dropout_prob: float | torch.Tensor = 0.0,
        reset_decoder_state: bool = False,
        constant_prev_state: bool = False,
        ablate_feedback: bool | torch.Tensor = False,
        task_name: str | None = None,
        pos_for_first_t: bool = False,
        num_position_steps: int | None = None,
        skip_computation: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """
        Predict at rollout rate before temporal alignment.

        Returns:
            pred_rollout: (B, C, T_rollout) in normalized space if enabled.
            gt_slice: (B, C, T_full) in original angle space.
            mask_slice: (B, T_full) before alignment.
        """
        emg = batch["emg"]
        user_idx = batch["user"]
        side = batch["side"]
        sample_idx = batch.get("_sample_idx", None)
        session_idx = batch.get("session_idx", None)

        joint_angles = batch["joint_angles"]
        no_ik_failure = batch["no_ik_failure"]

        batch_size = joint_angles.shape[0]
        device = joint_angles.device
        if isinstance(provide_initial_pos, torch.Tensor):
            provide_mask = provide_initial_pos.to(device=device, dtype=torch.bool)
            if provide_mask.ndim == 0:
                provide_mask = provide_mask.expand(batch_size)
        else:
            provide_mask = torch.full(
                (batch_size,), bool(provide_initial_pos), device=device, dtype=torch.bool
            )

        initial_pos = joint_angles[..., self.left_context]
        initial_pos_norm = (
            self._normalize_angles(initial_pos)
            if self.joint_angle_norm_enabled
            else initial_pos
        )
        initial_pos_zero = self._zero_or_learned_initial(initial_pos)
        provide_mask_view = provide_mask.view(-1, *([1] * (initial_pos.ndim - 1)))
        initial_pos = torch.where(provide_mask_view, initial_pos_norm, initial_pos_zero)

        if self.training:
            if isinstance(initial_pos_dropout_prob, torch.Tensor):
                drop_prob = initial_pos_dropout_prob.to(device=device, dtype=torch.float32)
                if drop_prob.ndim == 0:
                    drop_prob = drop_prob.expand(batch_size)
            else:
                drop_prob = torch.full(
                    (batch_size,),
                    float(initial_pos_dropout_prob),
                    device=device,
                    dtype=torch.float32,
                )
            if torch.any(drop_prob > 0.0):
                drop_mask = torch.rand(
                    batch_size, device=device, dtype=drop_prob.dtype
                ) < drop_prob
                drop_mask = drop_mask & provide_mask
                drop_mask = drop_mask.view(-1, *([1] * (initial_pos.ndim - 1)))
                initial_pos = torch.where(drop_mask, initial_pos_zero, initial_pos)

        start = self.left_context
        stop = None if self.right_context == 0 else -self.right_context
        gt_slice = joint_angles[..., slice(start, stop)]
        mask_slice = no_ik_failure[..., slice(start, stop)]
        gt_slice_norm = self._normalize_angles(gt_slice)
        if skip_computation:
            return gt_slice, gt_slice, mask_slice, {}

        if self.predict_delta:
            ref_pos = torch.where( # BD
                provide_mask_view, 
                initial_pos, # BD
                torch.broadcast_to(self.ref_pos_param[None, :], initial_pos.shape), # 1D -> BD
            )
        else:
            ref_pos = None

        # precompute features since they are shared.
        if self.tram_head is not None or self.domain_classifier is not None:
            if isinstance(self.network, TdsNetwork):
                features = self.network(
                    emg,
                    user_idx=user_idx,
                    sample_idx=sample_idx,
                    session_idx=session_idx,
                    side=side,
                )  # BCT
            else:
                features = self.network(emg)
        else:
            features = None
        pred_rollout = self._predict_pose(
            emg,
            initial_pos,
            gt_slice_norm,
            reset_decoder_state=reset_decoder_state,
            constant_prev_state=constant_prev_state,
            ablate_feedback=ablate_feedback,
            task_name=task_name,
            pos_for_first_t=pos_for_first_t,
            num_position_steps=num_position_steps,
            user_idx=user_idx,
            sample_idx=sample_idx,
            session_idx=session_idx,
            side=side,
            ref_pos=ref_pos,
            features=(features.detach() if (isinstance(features, torch.Tensor) and (self.tram_head is not None) and (self.training)) else features),
        )
        if self.predict_delta and not self.delta_feedback_pos and ref_pos is not None:
            pred_rollout = pred_rollout + ref_pos[:, :, None] # BDT

        
        if self.tram_head is not None and self.training:
            # TRAM: one path for with PI and one path without
            # Both paths share the feature extractor (self.network).
            # We choose to completely separate the entire decoder component
            # such that there are no shared parameters

            with self.parameter_mode('tram_', ('initial_pos_embedding',)) as _:
                tram_initial_pos_zero = self._zero_or_learned_initial(initial_pos)
            tram_initial_pos = torch.where(provide_mask_view, initial_pos_norm, tram_initial_pos_zero)
            if self.training and isinstance(drop_prob, torch.Tensor) and torch.any(drop_prob > 0.0):
                tram_initial_pos = torch.where(drop_mask, tram_initial_pos_zero, tram_initial_pos)

            if self.predict_delta:
                tram_ref_pos = torch.where( # BD
                    provide_mask_view, 
                    tram_initial_pos, # BD
                    torch.broadcast_to(self.tram_ref_pos_param[None, :], tram_initial_pos.shape), # 1D -> BD
                )
            else:
                tram_ref_pos = None


            with self.parameter_mode('tram_', ('initial_pos_embedding', 'ref_pos_param', 'decoder')) as _:
                features = self.tram_head(
                    features,
                    user_idx=user_idx,
                    sample_idx=sample_idx,
                    session_idx=session_idx,
                    side=side,
                )
                tram_pred_rollout = self._predict_pose(
                    emg,
                    tram_initial_pos,
                    gt_slice_norm,
                    reset_decoder_state=reset_decoder_state,
                    constant_prev_state=constant_prev_state,
                    ablate_feedback=ablate_feedback,
                    task_name=task_name,
                    pos_for_first_t=pos_for_first_t,
                    num_position_steps=num_position_steps,
                    user_idx=user_idx,
                    sample_idx=sample_idx,
                    session_idx=session_idx,
                    side=side,
                    ref_pos=tram_ref_pos,
                    features=features,
                )

            if self.predict_delta and not self.delta_feedback_pos and tram_ref_pos is not None:
                tram_pred_rollout = tram_pred_rollout + tram_ref_pos[:, :, None] # BDT
            pred_rollout = torch.cat([pred_rollout, tram_pred_rollout], dim=1) # (B, 2*D, T)

        if self.domain_classifier is not None:
            domain_labels = torch.where(user_idx == DEFAULT_USER_IDX, user_idx, 2*user_idx - 1 + side) # there are two sides. non-default users start at index 1.
            assert isinstance(features, torch.Tensor)
            domain_predictions = self.domain_classifier(features)
            aux_data = {
                'domain_predictions': domain_predictions,
                'domain_labels': domain_labels,
            }
        else:
            aux_data = {}

        return pred_rollout, gt_slice, mask_slice, aux_data

    def forward_with_adaptive_low_pass(
        self,
        batch: dict[str, torch.Tensor],
        betas: Sequence[float],
        freq: float,
        provide_initial_pos: bool | torch.Tensor,
        initial_pos_dropout_prob: float | torch.Tensor = 0.0,
        reset_decoder_state: bool = False,
        constant_prev_state: bool = False,
        ablate_feedback: bool | torch.Tensor = False,
        task_name: str | None = None,
        pos_for_first_t: bool = False,
        num_position_steps: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """
        Predict once, apply adaptive low-pass at rollout frequency for each beta,
        then align every filtered sequence to the full target length.

        Returns:
            preds_by_beta: (K, B, C, T_full)
            gt_slice: (B, C, T_full)
            mask_slice: (B, T_full)
        """
        pred_rollout, gt_slice, mask_slice, aux_data = self._predict_rollout(
            batch=batch,
            provide_initial_pos=provide_initial_pos,
            initial_pos_dropout_prob=initial_pos_dropout_prob,
            reset_decoder_state=reset_decoder_state,
            constant_prev_state=constant_prev_state,
            ablate_feedback=ablate_feedback,
            task_name=task_name,
            pos_for_first_t=pos_for_first_t,
            num_position_steps=num_position_steps,
        )
        pred_rollout = self._denormalize_angles(pred_rollout)

        if len(betas) == 0:
            raise ValueError("betas must contain at least one value")

        bsz, channels, t_rollout = pred_rollout.shape
        n_time = gt_slice.shape[-1]
        mask_aligned = self.align_mask(mask_slice, n_time)

        flat_series = pred_rollout.reshape(bsz * channels, t_rollout)
        beta_tensor = torch.as_tensor(betas, dtype=pred_rollout.dtype, device=pred_rollout.device)
        filtered = velocity_adaptive_filter(flat_series, beta_tensor, freq=freq)
        filtered = filtered.view(len(betas), bsz, channels, t_rollout)

        # Align each beta in one batched interpolate call.
        filtered_flat = filtered.view(len(betas) * bsz, channels, t_rollout)
        aligned_flat = self.align_predictions(filtered_flat, n_time)
        preds_by_beta = aligned_flat.view(len(betas), bsz, channels, n_time)
        return preds_by_beta, gt_slice, mask_aligned, aux_data

    def _predict_pose(
        self,
        emg: torch.Tensor,
        initial_pos: torch.Tensor,
        teacher_targets: torch.Tensor | None = None,
        **kwargs,
    ):
        raise NotImplementedError

    def align_predictions(self, pred: torch.Tensor, n_time: int):
        """Temporally resamples predictions to match the length of targets."""
        return interpolate(pred, size=n_time, mode="linear")

    def align_mask(self, mask: torch.Tensor, n_time: int):
        """Temporally resample mask to match the length of targets."""
        # 2D Inputs don't work for interpolate(), so we add a dummy channel dimension
        mask = mask[:, None].to(torch.float32)
        aligned = interpolate(mask, size=n_time, mode="nearest")
        return aligned.squeeze(1).to(torch.bool)

    def _zero_or_learned_initial(self, template: torch.Tensor) -> torch.Tensor:
        """Return zeros or a learned initial pose embedding expanded to batch."""
        if self.learn_initial_pos:
            return self.initial_pos_embedding[None].expand_as(template)
        return torch.zeros_like(template)

    def set_output_scale(self, scale: float) -> None:
        """Set the output scaling on the decoder or network if present."""
        if hasattr(self, "decoder") and hasattr(self.decoder, "scale"):
            self.decoder.scale = float(scale)
        elif hasattr(self.network, "scale"):
            self.network.scale = float(scale)

    def get_output_scale(self) -> float | None:
        """Return the current output scaling factor if present."""
        if hasattr(self, "decoder") and hasattr(self.decoder, "scale"):
            return float(self.decoder.scale)
        if hasattr(self.network, "scale"):
            return float(self.network.scale)
        return None


class PoseModule(BasePoseModule):
    """
    Tracks pose by predicting posititions or velocities,
    optionally given the initial state.
    """

    def __init__(
        self,
        network: nn.Module,
        predict_vel: bool = False,
        learn_initial_pos: bool = False,
        initial_pos_init: float = 0.0,
    ):
        super().__init__(
            network,
            learn_initial_pos=learn_initial_pos,
            initial_pos_init=initial_pos_init,
        )
        self.predict_vel = predict_vel

    def _predict_pose(
        self,
        emg: torch.Tensor,
        initial_pos: torch.Tensor,
        teacher_targets: torch.Tensor | None = None,
        **kwargs,
    ):
        if isinstance(self.network, TdsNetwork):
            pred = self.network(emg, **kwargs)  # BCT
        else:
            pred = self.network(emg)  # BCT
        if self.predict_vel:
            pred = initial_pos[..., None] + torch.cumsum(pred, -1)
        return pred


class StatePoseModule(BasePoseModule):
    """
    Tracks pose by predicting posititions or velocities, optionally given the initial
    state and conditioned on the previous state at each time point.
    """

    def __init__(
        self,
        network: nn.Module,
        decoder: nn.Module,
        state_condition: bool = True,
        predict_vel: bool = False,
        pos_for_first_t: bool = False,
        num_position_steps: int = 0,
        rollout_freq: int = 50,
        teacher_forcing: bool = False,
        n_decoder_resets: int | None = None,
        learn_initial_pos: bool = False,
        initial_pos_init: float = 0.0,
        tram_head: BaseTramHead | None = None,
        domain_classifier: nn.Module | None = None,
        **kwargs,
    ):
        super().__init__(
            network,
            learn_initial_pos=learn_initial_pos,
            initial_pos_init=initial_pos_init,
            tram_head=tram_head,
            domain_classifier=domain_classifier,
            **kwargs,
        )
        self.decoder = decoder
        self.state_condition = state_condition
        self.predict_vel = predict_vel
        self.pos_for_first_t = bool(pos_for_first_t)
        self.num_position_steps = int(num_position_steps)
        self.rollout_freq = rollout_freq
        self.teacher_forcing = teacher_forcing
        self.n_decoder_resets = (
            None if n_decoder_resets in (None, 0) else int(n_decoder_resets)
        )
        self.pos_head: LinearHead | None = None
        if tram_head is not None:
            self.tram_decoder = copy.deepcopy(decoder) # copy this to use in the tram PI path.
        if isinstance(self.decoder, SequentialLSTM) and self.predict_vel:
            scale = float(getattr(self.decoder, "scale", 1.0))
            self.pos_head = LinearHead(
                in_channels=self.decoder.hidden_size,
                out_channels=self.decoder.mlp_out[-1].out_features,
                scale=scale,
            )

    def _predict_pose(
        self,
        emg: torch.Tensor,
        initial_pos: torch.Tensor,
        teacher_targets: torch.Tensor | None = None,
        reset_decoder_state: bool = False,
        constant_prev_state: bool = False,
        ablate_feedback: bool | torch.Tensor = False,
        pos_for_first_t: bool = False,
        num_position_steps: int | None = None,
        features: torch.Tensor | None = None,
        **kwargs,
    ):
        if features is None:
            if isinstance(self.network, TdsNetwork):
                features = self.network(emg, **kwargs)  # BCT
            else:
                features = self.network(emg)
        preds = [initial_pos]
        base_prev_state = initial_pos

        # Resample features to rollout frequency
        seconds = (
            emg.shape[-1] - self.left_context - self.right_context
        ) / EMG_SAMPLE_RATE
        n_time = round(seconds * self.rollout_freq)
        features = interpolate(features, n_time, mode="linear", align_corners=True)

        # Resample teacher targets (ground truth slice) if needed
        need_teacher_seq = (
            teacher_targets is not None
            and (
                (self.teacher_forcing and self.training)
                or (self.training and self.n_decoder_resets)
            )
        )
        teacher_seq = None
        if need_teacher_seq:
            teacher_seq = interpolate(
                teacher_targets, n_time, mode="linear", align_corners=True
            )

        # Reset LSTM hidden state
        if isinstance(self.decoder, SequentialLSTM):
            self.decoder.reset_state()

        batch_size, features_C, features_T = features.shape
        device = features.device

        def _to_batch_bool(value: bool | torch.Tensor) -> torch.Tensor:
            if isinstance(value, torch.Tensor):
                mask = value.to(device=device, dtype=torch.bool)
                if mask.ndim == 0:
                    mask = mask.expand(batch_size)
                return mask
            return torch.full((batch_size,), bool(value), device=device, dtype=torch.bool)

        def _to_batch_int(value: int | torch.Tensor) -> torch.Tensor:
            if isinstance(value, torch.Tensor):
                vals = value.to(device=device)
                if vals.ndim == 0:
                    vals = vals.expand(batch_size)
                return vals.to(torch.int64)
            return torch.full((batch_size,), int(value), device=device, dtype=torch.int64)

        reset_mask = _to_batch_bool(reset_decoder_state)
        constant_prev_mask = _to_batch_bool(constant_prev_state)
        ablate_mask = _to_batch_bool(ablate_feedback)
        pos_for_first_mask = _to_batch_bool(pos_for_first_t)
        num_position_steps_val = (
            self.num_position_steps if num_position_steps is None else num_position_steps
        )
        num_position_steps_t = _to_batch_int(num_position_steps_val).to(torch.float32)
        num_position_steps_t = torch.round(
            num_position_steps_t * (self.rollout_freq / EMG_SAMPLE_RATE)
        ).to(torch.int64)
        feedback_state = self._zero_or_learned_initial(initial_pos)

        reset_steps: list[int] = []
        if (
            self.training
            and self.n_decoder_resets
            and self.n_decoder_resets > 0
            and n_time > 0
        ):
            segment = n_time / (self.n_decoder_resets + 1)
            for i in range(1, self.n_decoder_resets + 1):
                step = int(round(i * segment))
                if 0 < step < n_time:
                    reset_steps.append(step)
            reset_steps = sorted(set(reset_steps))
        reset_steps_iter = iter(reset_steps)
        next_reset_step = next(reset_steps_iter, None)

        use_pos_head = bool(pos_for_first_mask.any().item())
        if use_pos_head:
            if not isinstance(self.decoder, SequentialLSTM):
                raise TypeError(
                    "pos_for_first_t requires a SequentialLSTM decoder."
                )
            if not self.predict_vel:
                raise ValueError(
                    "pos_for_first_t requires predict_vel=True for velocity decoding."
                )
            if self.pos_head is None:
                raise RuntimeError(
                    "pos_head is not initialized for pos_for_first_t."
                )

        # Shortcut path for feedback ablation.
        # This was adapted from the lower code block
        #    so any new changes to the lower code block will not reflect here.
        if (
            isinstance(self.decoder, (SequentialLSTM, McLayerSequentialLSTM))
            and not use_pos_head
            and not self.predict_vel
            and next_reset_step is None
            and not reset_mask.any().item()
            and (not self.state_condition or ablate_mask.all().item())
            and int(os.getenv("USE_ABLATION_SHORTCUT", "1")) # should be int-able or not specified.
        ):
            assert initial_pos.ndim == 2
            assert feedback_state.ndim == 2
            # Shape: [B, C, T] -> [B, T, C]
            inputs = features.permute(0, 2, 1)
            B, T, _ = inputs.shape

            if self.state_condition:
                # t = 0 gets initial_pos, t > 0 gets feedback_state
                # Ensure initial_pos and feedback_state have shape [B, 1, C]
                init_s = initial_pos.unsqueeze(1)
                feed_s = feedback_state.unsqueeze(1)
                
                # Expand feedback_state across T-1 timesteps
                feed_s = feed_s.expand(-1, T - 1, -1)
                
                # Concatenate across sequence length T -> [B, T, C]
                prev_state = torch.cat([init_s, feed_s], dim=1)
                inputs = torch.cat([inputs, prev_state], dim=-1)

            if self.concat_ref_pos and self.predict_delta:
                ref_pos = kwargs['ref_pos']
                assert ref_pos.ndim == 2
                # Expand ref_pos across all T timesteps -> [B, T, C]
                ref_view = ref_pos.unsqueeze(1)
                ref_view = ref_view.expand(-1, T, -1)
                inputs = torch.cat([inputs, ref_view], dim=-1)

            # Parallel pass through LSTM
            if isinstance(self.decoder, McLayerSequentialLSTM):
                preds_tensor: torch.Tensor = self.decoder._non_sequential_forward(
                    inputs,
                    user_idx=kwargs['user_idx'],
                    sample_idx=kwargs['sample_idx'],
                )
            else:
                preds_tensor: torch.Tensor = self.decoder._non_sequential_forward(inputs)

            if self.predict_delta and self.delta_feedback_pos: 
                # Note, this is for compatibility with BasePoseModule,
                #    but it does not actually mean that delta is used for feedback,
                #    since this branch only executes for (not self.state_condition or ablate_mask.all().item())
                #    i.e. when there is no feedback at all, or for the feedback ablation condition,
                #    where the feedback dimensions are replaced by deterministic inputs.
                ref_pos = kwargs['ref_pos']
                assert ref_pos.ndim == 2
                ref_view = ref_pos.unsqueeze(1)
                preds_tensor = preds_tensor + ref_view

            preds_tensor = preds_tensor.permute(0, 2, 1) # [B, T, C] -> [B, C, T]
            return preds_tensor

        for t in range(features.shape[-1]):

            if isinstance(self.decoder, SequentialLSTM):
                if reset_mask.any().item():
                    if self.decoder.hidden is not None:
                        h, c = self.decoder.hidden
                        reset_view = reset_mask.view(1, -1, 1)
                        h = torch.where(reset_view, torch.zeros_like(h), h)
                        c = torch.where(reset_view, torch.zeros_like(c), c)
                        self.decoder.hidden = (h, c)

            if next_reset_step is not None and t == next_reset_step:
                if isinstance(self.decoder, SequentialLSTM):
                    self.decoder.reset_state()
                if teacher_seq is None:
                    raise ValueError(
                        "Decoder resets require teacher targets for supervision."
                    )
                preds[-1] = teacher_seq[:, :, t].clone()
                next_reset_step = next(reset_steps_iter, None)

            # Prepare decoder inputs
            inputs = features[:, :, t]
            if self.state_condition:
                prev_state = preds[-1]
                if constant_prev_mask.any().item():
                    prev_view = constant_prev_mask.view(-1, *([1] * (prev_state.ndim - 1)))
                    prev_state = torch.where(prev_view, base_prev_state, prev_state)
                if self.teacher_forcing and self.training and teacher_seq is not None:
                    prev_state = teacher_seq[:, :, t]
                if ablate_mask.any().item():
                    ablate_state = initial_pos if t == 0 else feedback_state
                    ablate_view = ablate_mask.view(-1, *([1] * (prev_state.ndim - 1)))
                    prev_state = torch.where(ablate_view, ablate_state, prev_state)
                inputs = torch.concat([inputs, prev_state], dim=-1)
            if self.concat_ref_pos and self.predict_delta:
                ref_pos = kwargs['ref_pos']
                inputs = torch.concat([inputs, ref_pos], dim=-1)

            # Predict pose
            if use_pos_head:
                if self.decoder.hidden is None:
                    batch_size = inputs.size(0)
                    device = inputs.device
                    size = (self.decoder.num_layers, batch_size, self.decoder.hidden_size)
                    self.decoder.hidden = (
                        torch.zeros(*size, device=device),
                        torch.zeros(*size, device=device),
                    )
                out, self.decoder.hidden = self.decoder.lstm(inputs[:, None], self.decoder.hidden)
                hidden = out[:, 0]
                base_pred = self.decoder.mlp_out(hidden) * self.decoder.scale
                if self.predict_vel:
                    base_pred = preds[-1] + base_pred
                use_pos_mask = pos_for_first_mask & (t < num_position_steps_t)
                if use_pos_mask.any().item():
                    pos_pred = self.pos_head(hidden)
                    use_pos_view = use_pos_mask.view(-1, *([1] * (pos_pred.ndim - 1)))
                    pred = torch.where(use_pos_view, pos_pred, base_pred)
                else:
                    pred = base_pred
            else:
                pred = self.decoder(inputs)
                if self.predict_vel:
                    pred = pred + preds[-1]
                if self.predict_delta and self.delta_feedback_pos:
                    ref_pos = kwargs['ref_pos']
                    pred = pred + ref_pos
            preds.append(pred)

        # Remove first pred, because it is the initial_pos (not a network prediction)
        return torch.stack(preds[1:], dim=-1)


class VEMG2PoseWithInitialState(BasePoseModule):
    """
    Predict pose for num_position_steps steps, then integrate the velocity thereafter.
    """

    def __init__(
        self,
        network: nn.Module,
        decoder: nn.Module,
        num_position_steps: int,
        state_condition: bool = True,
        rollout_freq: int = 50,
        teacher_forcing: bool = False,
        learn_initial_pos: bool = False,
        initial_pos_init: float = 0.0,
    ):
        super().__init__(
            network,
            learn_initial_pos=learn_initial_pos,
            initial_pos_init=initial_pos_init,
        )
        self.decoder = decoder
        self.num_position_steps = num_position_steps
        self.state_condition = state_condition
        self.rollout_freq = rollout_freq
        self.teacher_forcing = teacher_forcing

    def _predict_pose(
        self,
        emg: torch.Tensor,
        initial_pos: torch.Tensor,
        teacher_targets: torch.Tensor | None = None,
        reset_decoder_state: bool = False,
        constant_prev_state: bool = False,
        ablate_feedback: bool | torch.Tensor = False,
        **kwargs,
    ):
        if isinstance(self.network, TdsNetwork):
            features = self.network(emg, **kwargs)  # BCT
        else:
            features = self.network(emg)

        # Resample features to rollout frequency
        seconds = (
            emg.shape[-1] - self.left_context - self.right_context
        ) / EMG_SAMPLE_RATE
        n_time = round(seconds * self.rollout_freq)
        features = interpolate(features, n_time, mode="linear", align_corners=True)

        teacher_seq = None
        if self.teacher_forcing and teacher_targets is not None:
            teacher_seq = interpolate(
                teacher_targets, n_time, mode="linear", align_corners=True
            )

        # Reset LSTM hidden state
        if isinstance(self.decoder, SequentialLSTM):
            self.decoder.reset_state()

        batch_size = features.shape[0]
        device = features.device

        def _to_batch_bool(value: bool | torch.Tensor) -> torch.Tensor:
            if isinstance(value, torch.Tensor):
                mask = value.to(device=device, dtype=torch.bool)
                if mask.ndim == 0:
                    mask = mask.expand(batch_size)
                return mask
            return torch.full((batch_size,), bool(value), device=device, dtype=torch.bool)

        reset_mask = _to_batch_bool(reset_decoder_state)
        constant_prev_mask = _to_batch_bool(constant_prev_state)
        ablate_mask = _to_batch_bool(ablate_feedback)
        feedback_state = self._zero_or_learned_initial(initial_pos)

        # Compute num_position_steps at the new sample rate
        num_position_steps = round(
            self.num_position_steps * (self.rollout_freq / EMG_SAMPLE_RATE)
        )
        preds = [initial_pos]

        for t in range(features.shape[-1]):

            if isinstance(self.decoder, SequentialLSTM):
                if reset_mask.any().item():
                    if self.decoder.hidden is not None:
                        h, c = self.decoder.hidden
                        reset_view = reset_mask.view(1, -1, 1)
                        h = torch.where(reset_view, torch.zeros_like(h), h)
                        c = torch.where(reset_view, torch.zeros_like(c), c)
                        self.decoder.hidden = (h, c)

            # Prepare decoder inputs
            prev_state = preds[-1]
            if constant_prev_mask.any().item():
                prev_view = constant_prev_mask.view(-1, *([1] * (prev_state.ndim - 1)))
                prev_state = torch.where(prev_view, initial_pos, prev_state)
            if (
                self.teacher_forcing
                and self.training
                and teacher_seq is not None
                and t < teacher_seq.shape[-1]
            ):
                prev_state = teacher_seq[:, :, t]
            if ablate_mask.any().item():
                ablate_state = initial_pos if t == 0 else feedback_state
                ablate_view = ablate_mask.view(-1, *([1] * (prev_state.ndim - 1)))
                prev_state = torch.where(ablate_view, ablate_state, prev_state)

            inputs = features[:, :, t]
            if self.state_condition:
                inputs = torch.concat([inputs, prev_state], dim=-1)

            # Predict pose and velocity
            output = self.decoder(inputs)  # BC
            pos, vel = torch.split(output, output.shape[1] // 2, dim=1)

            # Predict pose for the first num_position_steps
            # then integrate velocity thereafter
            pred = pos if t < num_position_steps else preds[-1] + vel
            preds.append(pred)

        # Remove first pred, because it is the initial_pos (not a network prediction)
        return torch.stack(preds[1:], dim=-1)
