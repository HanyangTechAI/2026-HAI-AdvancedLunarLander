"""Smoke tests for pygame control-scheme handling."""

from __future__ import annotations

import os
from pathlib import Path

import pygame

from advanced_lunar_lander.game.playable import SandboxGame


def test_qe_control_scheme_uses_only_qe_rotation_keys() -> None:
    """QE scheme should ignore J/L and only map Q/E into the rotation channel."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    game = SandboxGame(Path("configs/default_solar_system.toml"), 960, 640, control_scheme="qe")
    try:
        game.held_keys.update({pygame.K_w, pygame.K_q, pygame.K_j})
        action = game._current_action()
        assert action.tolist() == [1.0, 0.0, 0.0, 1.0]
    finally:
        pygame.quit()


def test_jl_control_scheme_uses_only_jl_rotation_keys() -> None:
    """JL scheme should ignore Q/E and only map J/L into the offset channel."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    game = SandboxGame(Path("configs/default_solar_system.toml"), 960, 640, control_scheme="jl")
    try:
        game.held_keys.update({pygame.K_w, pygame.K_q, pygame.K_j})
        action = game._current_action()
        assert action.tolist() == [1.0, 0.0, -1.0, 0.0]
    finally:
        pygame.quit()


def test_scancode_input_supports_layout_independent_controls() -> None:
    """Physical scancodes should drive controls even when logical key mapping differs."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    game = SandboxGame(Path("configs/default_solar_system.toml"), 960, 640, control_scheme="qe")
    try:
        game.held_scancodes.update({pygame.KSCAN_W, pygame.KSCAN_Q})
        action = game._current_action()
        assert action.tolist() == [1.0, 0.0, 0.0, 1.0]
    finally:
        pygame.quit()


def test_panel_adjustment_commits_only_after_release() -> None:
    """Tuning changes should defer simulation rebuild until the held key is released."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    game = SandboxGame(Path("configs/default_solar_system.toml"), 960, 640, control_scheme="qe")
    try:
        index = next(i for i, param in enumerate(game.tunable_params) if param.label == "ship.dry_mass")
        game.selected_param = index
        initial_value = game.tunable_params[index].value()
        initial_simulation = game.simulation

        game._adjust_selected_param(+1)

        assert game.tunable_params[index].value() == initial_value + 1.0
        assert game.simulation is initial_simulation
        assert game._panel_dirty is True

        game._commit_panel_adjustments()

        assert game.simulation is not initial_simulation
        assert game._panel_dirty is False
    finally:
        pygame.quit()
