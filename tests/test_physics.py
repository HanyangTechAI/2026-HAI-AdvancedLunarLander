"""Focused physics regression tests for reset and scenario rules."""

from pathlib import Path

import numpy as np

from advanced_lunar_lander.config import load_scenario
from advanced_lunar_lander.sim.physics import ContactSnapshot, SolarSystemSimulation


def test_fixed_planet_phases_reset_to_same_positions() -> None:
    """Bodies with explicit phases should return to the same orbit angle on reset."""
    simulation = SolarSystemSimulation(load_scenario(Path("configs/default_solar_system.toml")))

    first = simulation.reset()
    second = simulation.reset()

    first_aster = next(body for body in first.bodies if body.name == "Aster")
    second_aster = next(body for body in second.bodies if body.name == "Aster")
    assert np.allclose(first_aster.position, second_aster.position)


def test_randomized_planet_phases_change_between_resets() -> None:
    """Bodies without fixed phases should start at different angles on later resets."""
    simulation = SolarSystemSimulation(load_scenario(Path("configs/lab_solar_system.toml")))
    simulation.set_seed(123)

    first = simulation.reset()
    second = simulation.reset()

    first_aster = next(body for body in first.bodies if body.name == "Aster")
    second_aster = next(body for body in second.bodies if body.name == "Aster")
    assert not np.allclose(first_aster.position, second_aster.position)


def test_leg_joints_hold_rest_angle_without_contact() -> None:
    """Airborne leg joints should settle near the lower stop without flailing."""
    simulation = SolarSystemSimulation(load_scenario(Path("configs/default_solar_system.toml")))
    simulation.reset()

    lower = simulation.scenario.ship.leg_joint_lower_angle
    motor_speed = simulation.scenario.ship.leg_joint_motor_speed
    for _ in range(20):
        simulation.step(np.zeros(4, dtype=np.float64))

    assert np.all(simulation.ship.leg_angles >= lower)
    assert np.all(simulation.ship.leg_angles <= lower + 0.08)
    assert np.all(np.abs(simulation.ship.leg_angular_velocities) <= motor_speed + 0.03)


def test_sun_contact_counts_as_hull_contact_even_for_legs() -> None:
    """Leg-first contact with the sun should still be treated as a hazardous body contact."""
    simulation = SolarSystemSimulation(load_scenario(Path("configs/default_solar_system.toml")))
    simulation.reset()

    sun = next(body for body in simulation.body_states_at(simulation.elapsed_time) if body.kind == "sun")
    simulation.ship.angle = 0.0
    simulation.ship.leg_angles[:] = simulation.scenario.ship.leg_joint_upper_angle
    simulation.ship.position = sun.position + np.array([0.0, sun.config.radius + 3.5])
    simulation.ship.velocity[:] = 0.0

    snapshot = simulation._contact_snapshot(simulation.body_states_at(simulation.elapsed_time))

    assert snapshot is not None
    assert snapshot.body.kind == "sun"
    assert snapshot.leg_contacts.sum() >= 1.0
    assert snapshot.hull_contact is True


def test_stable_stop_on_planet_no_longer_requires_landing_pad() -> None:
    """Any target-planet surface contact can count as landing once the ship fully settles."""
    simulation = SolarSystemSimulation(load_scenario(Path("configs/default_solar_system.toml")))
    simulation.reset()

    target_body = next(body for body in simulation.body_states_at(simulation.elapsed_time) if body.name == "Brim")
    snapshot = ContactSnapshot(
        body=target_body,
        hull_contact=False,
        hull_penetration=0.0,
        leg_contacts=np.ones(2, dtype=np.float64),
        leg_penetrations=np.zeros(2, dtype=np.float64),
        leg_normals=np.zeros((2, 2), dtype=np.float64),
        relative_velocity=np.zeros(2, dtype=np.float64),
        relative_speed=0.0,
        surface_normal=np.array([0.0, 1.0], dtype=np.float64),
        tilt_error=1.8,
        safe_speed=True,
        safe_spin=True,
    )

    contact = None
    for _ in range(int(np.ceil(simulation.scenario.rules.landing_hold_time / simulation.dt)) + 1):
        contact = simulation._evaluate_contact_from_snapshot(snapshot)

    assert contact is not None
    assert contact.body_name == "Brim"
    assert contact.landed is True


def test_one_leg_contact_generates_box2d_rotation() -> None:
    """A one-leg impact should create angular motion through the Box2D joints and contact solver."""
    scenario = load_scenario(Path("configs/default_solar_system.toml"))
    template = SolarSystemSimulation(scenario)
    template.reset()
    body = next(body for body in template._collect_body_states() if body.name == "Aster")

    found_result = None
    # 다리 기하를 튜닝해도 테스트가 쉽게 깨지지 않도록, 현재 형상에서
    # "한쪽 다리가 먼저 닿는" 몇 가지 근처 배치를 순회해 본다.
    for dx in [8.0, 10.0, 12.0, 14.0, 16.0, 18.0]:
        for dy in [-6.0, -4.0, -2.0]:
            simulation = SolarSystemSimulation(load_scenario(Path("configs/default_solar_system.toml")))
            simulation.reset()
            ship_position = body.position + np.array(
                [dx, body.config.radius + simulation.scenario.ship.radius + dy],
                dtype=np.float64,
            )
            simulation._hull_body.angle = 0.0
            simulation._hull_body.position = tuple(ship_position)
            simulation._hull_body.linearVelocity = (0.0, -2.0)
            for leg_body in simulation._leg_bodies:
                leg_body.linearVelocity = (0.0, -2.0)
                leg_body.angularVelocity = 0.0

            result = None
            for _ in range(3):
                result = simulation.step(np.zeros(4, dtype=np.float64))

            if result is not None and result.ship.leg_contacts.sum() >= 1.0 and abs(result.ship.angular_velocity) > 0.0:
                found_result = result
                break
        if found_result is not None:
            break

    assert found_result is not None
    assert found_result.ship.leg_contacts.sum() >= 1.0
    assert abs(found_result.ship.angular_velocity) > 0.0


def test_offset_thruster_keeps_torque_but_flips_linear_direction() -> None:
    """J/L should keep the same spin direction while moving opposite laterally."""
    simulation = SolarSystemSimulation(load_scenario(Path("configs/default_solar_system.toml")))
    simulation.reset()

    result = simulation.step(np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64))

    assert result.ship.velocity[0] < 0.0
    assert result.ship.angular_velocity > 0.0


def test_qe_constant_rotation_mode_sets_target_spin() -> None:
    """Default QE mode should accelerate toward a capped target angular speed."""
    simulation = SolarSystemSimulation(load_scenario(Path("configs/default_solar_system.toml")))
    simulation.reset()

    first = simulation.step(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64))
    for _ in range(12):
        result = simulation.step(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64))

    assert 0.0 < first.ship.angular_velocity < simulation.scenario.ship.constant_rotation_speed
    assert np.isclose(result.ship.angular_velocity, simulation.scenario.ship.constant_rotation_speed)


def test_qe_rotation_stays_constant_even_if_old_torque_mode_is_requested() -> None:
    """Legacy torque-mode config values should now map to acceleration-mode QE control."""
    scenario = load_scenario(Path("configs/default_solar_system.toml"))
    scenario.ship.rotation_control_mode = "torque"
    simulation = SolarSystemSimulation(scenario)
    simulation.reset()

    result = simulation.step(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64))

    assert result.ship.angular_velocity > 0.0
    assert not np.isclose(result.ship.angular_velocity, simulation.scenario.ship.constant_rotation_speed)


def test_qe_stop_does_not_leave_leg_momentum_reapplying_spin() -> None:
    """Stopping QE spin in mid-air should decay back to rest without leg-induced re-spin."""
    simulation = SolarSystemSimulation(load_scenario(Path("configs/default_solar_system.toml")))
    simulation.reset()

    for _ in range(10):
        simulation.step(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64))
    result = None
    for _ in range(12):
        result = simulation.step(np.zeros(4, dtype=np.float64))

    assert result is not None
    assert np.isclose(result.ship.angular_velocity, 0.0, atol=1e-6)
    assert np.allclose(result.ship.leg_angular_velocities, 0.0, atol=1e-6)


def test_qe_acceleration_mode_accumulates_spin() -> None:
    """Acceleration-mode QE should add angular velocity instead of snapping to a fixed target."""
    scenario = load_scenario(Path("configs/default_solar_system.toml"))
    scenario.ship.rotation_control_mode = "acceleration"
    simulation = SolarSystemSimulation(scenario)
    simulation.reset()

    first = simulation.step(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64))
    second = simulation.step(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64))

    assert first.ship.angular_velocity > 0.0
    assert second.ship.angular_velocity > first.ship.angular_velocity


def test_jl_idle_auto_brake_reduces_spin_only_without_input_in_air() -> None:
    """JL constant mode should auto-brake angular velocity toward zero only during airborne idle."""
    scenario = load_scenario(Path("configs/default_solar_system.toml"))
    scenario.ship.rotation_control_mode = "jl_constant"
    scenario.ship.idle_angular_brake_acceleration = 1.2
    simulation = SolarSystemSimulation(scenario)
    simulation.reset()

    simulation._hull_body.angularVelocity = 0.5
    simulation._leg_bodies[0].angularVelocity = 0.5
    simulation._leg_bodies[1].angularVelocity = 0.5

    first = simulation.step(np.zeros(4, dtype=np.float64))
    second = simulation.step(np.zeros(4, dtype=np.float64))

    assert 0.0 <= second.ship.angular_velocity < first.ship.angular_velocity < 0.5
