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
