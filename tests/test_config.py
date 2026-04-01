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
