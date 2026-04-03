"""Basic regression tests for scenario loading."""

from pathlib import Path

from advanced_lunar_lander.config import load_scenario


def test_load_default_scenario() -> None:
    """The default scenario should load the expected mission and body counts."""
    scenario = load_scenario(Path("configs/default_solar_system.toml"))
    assert scenario.sun.name == "Helios"
    assert scenario.sun.gravity_parameter > 0.0
    assert len(scenario.planets) == 4
    assert scenario.mission.source_planet == "Aster"
    assert scenario.mission.target_planet == "Brim"
    assert scenario.ship.rotation_control_mode == "constant"
    assert scenario.ship.leg_joint_upper_angle > scenario.ship.leg_joint_lower_angle


def test_load_sunless_and_single_planet_scenarios() -> None:
    """Alternate configs should support no sun and different planet counts."""
    sunless = load_scenario(Path("configs/sunless_orbits.toml"))
    assert sunless.sun is None
    assert [planet.name for planet in sunless.planets] == ["Iris", "Moss", "Vanta"]
    assert sunless.planets[0].color == (255, 140, 150)

    single = load_scenario(Path("configs/single_planet_only.toml"))
    assert single.sun is None
    assert len(single.planets) == 1
    assert single.planets[0].name == "Haven"


def test_load_lab_scenario_with_rules() -> None:
    """Lab config should disable normal termination paths."""
    lab = load_scenario(Path("configs/lab_solar_system.toml"))
    assert lab.rules.randomize_planet_phases_on_reset is True
    assert lab.rules.terminate_on_success is False
    assert lab.rules.terminate_on_hull_failure is False
    assert lab.rules.damage_enabled is False
    assert any(planet.phase is None for planet in lab.planets)
