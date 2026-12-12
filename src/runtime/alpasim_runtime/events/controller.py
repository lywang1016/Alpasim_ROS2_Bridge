# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Controller event for the split policy pipeline.

Runs the controller and vehicle model, writing the unconstrained pose and
estimated state to StepContext.
"""

from __future__ import annotations

import os

import numpy as np
from alpasim_runtime.events.base import EventPriority, EventQueue, RecurringEvent
from alpasim_runtime.events.force_gt_utils import controller_reference_trajectory
from alpasim_runtime.events.state import RolloutState, ServiceBundle
from alpasim_utils import geometry


def _handoff_motion(trajectory, now_us):
    """Use only committed rig poses. Warm-up DynamicState entries may be zero."""
    stamps = trajectory.timestamps_us
    if len(stamps) < 2 or int(stamps[-1]) != now_us:
        raise ValueError("Missing ego history at the ROS handoff")

    def interval(i):
        dt = (int(stamps[i]) - int(stamps[i - 1])) * 1e-6
        if dt <= 0:
            raise ValueError("Non-increasing ego timestamps at the ROS handoff")
        delta = trajectory.get_pose(i - 1).inverse() @ trajectory.get_pose(i)
        return delta, dt

    delta, dt = interval(-1)
    velocity = np.asarray(delta.vec3, dtype=np.float64) / dt
    q = np.asarray(delta.quat, dtype=np.float64)
    rate = (2.0 if q[3] >= 0 else -2.0) * q[:3] / dt
    ax = 0.0
    if len(stamps) >= 3:
        prior, prior_dt = interval(-2)
        # The two secant velocities refer to the midpoints of their intervals.
        ax = 2.0 * (velocity[0] - prior.vec3[0] / prior_dt) / (dt + prior_dt)
    if not np.isfinite([*velocity, *rate, ax]).all():
        raise ValueError("Non-finite ego motion at the ROS handoff")
    return velocity, rate, float(ax)


class ControllerEvent(RecurringEvent):
    """Run controller + vehicle model, writing results to StepContext."""

    priority: int = EventPriority.CONTROLLER

    def __init__(
        self,
        timestamp_us: int,
        control_timestep_us: int,
        services: ServiceBundle,
    ):
        super().__init__(timestamp_us=timestamp_us)
        self.interval_us = control_timestep_us
        self.services = services

    async def run(self, state: RolloutState, queue: EventQueue) -> None:
        ctx = state.step_context

        # --- Sanity checks ---
        assert ctx is not None, "StepContext missing — PolicyEvent did not run"
        assert (
            ctx.step_start_us == self.timestamp_us
        ), f"StepContext timestamp mismatch: {ctx.step_start_us} != {self.timestamp_us}"
        assert (
            ctx.driver_trajectory is not None
        ), "driver_trajectory not set by PolicyEvent"

        # --- Controller + vehicle model ---
        ctx.ego_true, ctx.ego_estimated = await self._run_controller(state)

    async def _run_controller(
        self, state: RolloutState
    ) -> tuple[geometry.DynamicTrajectory, geometry.DynamicTrajectory]:
        """Run the controller and vehicle model.

        Returns (ego_true, ego_estimated) as DynamicTrajectory pairs.
        """
        ctx = state.step_context
        assert ctx is not None
        planner_delay_buffer = self.services.planner_delay_buffer
        controller = self.services.controller

        step_start_us = ctx.step_start_us
        target_time_us = ctx.target_time_us
        force_gt = ctx.force_gt
        reference_trajectory_of_rig_in_local = ctx.driver_trajectory
        assert reference_trajectory_of_rig_in_local is not None

        pose_local_to_rig = state.ego_trajectory.last_pose

        if force_gt:
            fallback_trajectory_local_to_rig = state.force_gt_trajectory
            fallback_range_us = state.force_gt_trajectory.time_range_us
            if step_start_us not in fallback_range_us:
                raise ValueError(
                    "force-GT trajectory does not cover controller step start: "
                    f"step_start_us={step_start_us}, "
                    f"trajectory_range={fallback_range_us}"
                )
            if target_time_us not in fallback_range_us:
                raise ValueError(
                    "force-GT trajectory does not cover controller target: "
                    f"target_time_us={target_time_us}, "
                    f"trajectory_range={fallback_range_us}"
                )

            reference_trajectory_of_rig_in_local = controller_reference_trajectory(
                state.force_gt_trajectory, step_start_us
            )

            dt = (target_time_us - step_start_us) / 1e6
            pose_local_to_rig_t0 = state.force_gt_trajectory.interpolate_pose(
                step_start_us
            )
            pose_local_to_rig_t1 = state.force_gt_trajectory.interpolate_pose(
                target_time_us
            )
        else:
            assert len(state.ego_trajectory.timestamps_us) >= 2, (
                "ego_trajectory must have at least 2 entries by the time the "
                "controller runs (seeded with [t0, t1] during initialization)"
            )
            dt = (
                state.ego_trajectory.timestamps_us[-1]
                - state.ego_trajectory.timestamps_us[-2]
            ) / 1e6
            pose_local_to_rig_t0 = state.ego_trajectory.get_pose(-2)
            pose_local_to_rig_t1 = state.ego_trajectory.last_pose

            fallback_trajectory_local_to_rig = reference_trajectory_of_rig_in_local

        planner_delay_buffer.add(
            reference_trajectory_of_rig_in_local.transform(pose_local_to_rig.inverse()),
            step_start_us,
        )
        rig_reference_trajectory = planner_delay_buffer.at(step_start_us)

        pose_rig0_to_rig1 = pose_local_to_rig_t0.inverse() @ pose_local_to_rig_t1
        rig_linear_velocity_in_rig = pose_rig0_to_rig1.vec3 / dt
        rig_angular_velocity_in_rig = 2.0 * pose_rig0_to_rig1.quat[0:3] / dt

        # Force-GT overrides the returned pose only during warm-up. For the
        # first real step, synchronize dynamics but execute the planner's path.
        handoff = (
            os.environ.get("ALPASIM_ROS_HANDOFF") == "1"
            and not force_gt
            and state.unbound.force_gt_duration_us > 0
            and step_start_us == state.unbound.closed_loop_start_us
        )
        extra = {}
        if handoff:
            rig_linear_velocity_in_rig, rig_angular_velocity_in_rig, ax = (
                _handoff_motion(state.ego_trajectory, step_start_us)
            )
            extra["handoff_acceleration"] = ax

        propagated_states = await controller.run_controller_and_vehicle(
            now_us=step_start_us,
            pose_local_to_rig=pose_local_to_rig,
            rig_linear_velocity_in_rig=rig_linear_velocity_in_rig,
            rig_angular_velocity_in_rig=rig_angular_velocity_in_rig,
            rig_reference_trajectory_in_rig=rig_reference_trajectory,
            future_us=target_time_us,
            force_gt=force_gt,
            fallback_trajectory_local_to_rig=fallback_trajectory_local_to_rig,
            pose_reporting_interval_us=state.unbound.pose_reporting_interval_us
            or state.unbound.control_timestep_us,
            **extra,
        )

        # Convert list[PropagatedPosesAtTime] → two DynamicTrajectory instances.
        timestamps = np.array(
            [s.timestamp_us for s in propagated_states], dtype=np.uint64
        )
        true_poses = [s.pose_local_to_rig for s in propagated_states]
        est_poses = [s.pose_local_to_rig_estimate for s in propagated_states]
        true_dynamics = geometry.dynamic_states_to_array(
            [s.dynamic_state for s in propagated_states]
        )
        est_dynamics = geometry.dynamic_states_to_array(
            [s.dynamic_state_estimated for s in propagated_states]
        )

        ego_true = geometry.DynamicTrajectory.from_trajectory_and_dynamics(
            geometry.Trajectory.from_poses(timestamps, true_poses),
            true_dynamics,
        )
        ego_estimated = geometry.DynamicTrajectory.from_trajectory_and_dynamics(
            geometry.Trajectory.from_poses(timestamps, est_poses),
            est_dynamics,
        )
        return ego_true, ego_estimated
