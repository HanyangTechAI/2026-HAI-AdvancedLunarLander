"""Advanced Lunar Lander의 핵심 물리 루프.

이 파일은 pygame 렌더링이나 Gymnasium 래퍼와 분리된 "순수 시뮬레이션" 계층이다.
행성 공전, 중력, 우주선 추력, Box2D 다리 조인트, 접촉 판정, 종료 조건이 모두 여기 있다.

특히 아래 상수들은 튜닝 포인트이므로:
- 값을 바꾸면 무엇이 달라지는지
- 현재 메인 Box2D 경로에서 실제로 쓰이는지
를 한국어 주석으로 바로 옆에 적어둔다.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import acos, atan2, cos, sin, tau

import numpy as np
from Box2D.b2 import circleShape, contactListener, fixtureDef, polygonShape, revoluteJointDef, world as b2World

from advanced_lunar_lander.sim.models import BodyState, ContactReport, ScenarioConfig, ShipState, StepResult, wrap_angle

# ---------------------------------------------------------------------------
# 수치 안정성 / 공통 임계값
# ---------------------------------------------------------------------------
EPSILON = 1e-9
ANGULAR_REST_EPSILON = 0.06
ANGULAR_REST_ACCEL_EPSILON = 1e-6
POSITION_EPSILON = 1e-3
LEG_ANGLE_EPSILON = 1e-4

# 착륙을 "완전히 멈췄다"고 간주할 때 쓰는 내부 한계값이다.
# 각 행성의 safe_landing_* 값이 더 크더라도, 이 값보다 더 느려야 정지 착륙으로 본다.
LANDING_REST_LINEAR_SPEED_MAX = 0.9
LANDING_REST_ANGULAR_SPEED_MAX = 0.12

# 원형 행성 표면에서는 접촉이 한 프레임씩 끊겨 보일 수 있어서,
# 다리 접촉 표시를 이 시간만큼 잠깐 유지한다.
LEG_CONTACT_GRACE_TIME = 0.08

# ---------------------------------------------------------------------------
# Box2D 충돌 카테고리
# ---------------------------------------------------------------------------
# 천체(행성/태양) 표면
GROUND_CATEGORY_BITS = 0x0001
# 우주선 본체
HULL_CATEGORY_BITS = 0x0010
# 우주선 다리
LEG_CATEGORY_BITS = 0x0020

# ---------------------------------------------------------------------------
# Box2D solver / 마찰 관련 상수
# ---------------------------------------------------------------------------
# 원본 LunarLander와 비슷하게 solver 반복을 높게 둔다.
BOX2D_VELOCITY_ITERATIONS = 6 * 30
BOX2D_POSITION_ITERATIONS = 2 * 30

# 본체 표면 마찰.
# 다리/천체 마찰은 설정값으로 따로 조절하고, hull은 지금처럼 낮게 유지한다.
SURFACE_FRICTION = 0.1

# ---------------------------------------------------------------------------
# 입력 deadzone / 연료 사용량 가중치
# ---------------------------------------------------------------------------
# 회전 입력(Q/E)을 이 값보다 약하게 주면 무시한다.
ROTATION_INPUT_DEADZONE = 0.05

# 메인 엔진 분사 위치를 본체 중심에서 얼마나 아래로 둘지 정하는 비율.
# 값을 키우면 분사 위치가 더 아래로 내려간다.
MAIN_ENGINE_NOZZLE_OFFSET_SCALE = 0.85

# 각 입력 채널이 연료를 얼마나 빨리 쓰는지 정하는 가중치.
FUEL_WEIGHT_MAIN = 1.0
FUEL_WEIGHT_LATERAL = 0.65
FUEL_WEIGHT_OFFSET = 0.85
FUEL_WEIGHT_ROTATION = 0.55

# 중력 근처 발산을 막는 softening 비율.
# 값이 커질수록 행성 표면 가까이에서 중력이 덜 급격해진다.
GRAVITY_SOFTENING_RADIUS_SCALE = 0.8

# ---------------------------------------------------------------------------
# 다리 물리 / 조인트 관련 상수
# ---------------------------------------------------------------------------
# 원본 LunarLander처럼 "몸체 density 5 : 다리 density 1" 비율을 맞추기 위한 계수.
# 값을 키우면 다리가 더 무거워져 충돌 때 더 큰 영향을 준다.
LEG_DENSITY_RATIO = 1.0 / 5.0

# 아래 두 값은 현재 메인 Box2D 경로(step)에서는 직접 사용되지 않는
# 예전 커스텀 다리 압축 모델 보조 상수다. 현재는 레거시 분석/비교용으로 남아 있다.
LEG_MOTOR_RESPONSE = 10.0
LEG_CONTACT_COMPRESSION_GAIN = 0.42
LEG_CONTACT_SPEED_GAIN = 0.06

# ---------------------------------------------------------------------------
# 우주선 / 다리 기하 상수
# ---------------------------------------------------------------------------
# 원본 LunarLander 본체/다리 비율이 17을 기준으로 잡혀 있어서,
# 현재 프로젝트의 ship.radius를 이 기준 반지름으로 환산해 사용한다.
LUNAR_LANDER_REFERENCE_RADIUS = 17.0

# 몸체 좌우 직선 폭 비율. 값을 키우면 AND-gate 몸체가 더 넓어진다.
HULL_SIDE_X_SCALE = 0.9
# 몸체 직사각형 바닥 높이. 값을 올리면 "몸체가 위로 올라가고", 내리면 더 낮아진다.
# 최근 튜닝에서는 몸체가 다리보다 먼저 닿지 않도록 조금 더 올린 상태다.
HULL_BOTTOM_Y_SCALE = -0.52
# 몸체 곡면이 시작되는 어깨 높이. 값을 올리면 밑변은 그대로 두고
# AND-gate처럼 직선 벽이 더 길어진 뒤 위쪽 반원부가 시작한다.
HULL_SHOULDER_Y_SCALE = 0.42

# 몸체 윗부분 반원의 세로 반지름 비율.
# 값을 키우면 폭은 유지하면서 위쪽 둥근 부분만 더 높아진다.
HULL_ARC_VERTICAL_SCALE = 1.02
# 곡면을 몇 점으로 근사할지. 너무 크면 Box2D polygon 꼭짓점 제한에 걸릴 수 있다.
HULL_ARC_SAMPLE_COUNT = 10

# 다리 렌더/보조 기하에서 쓰는 몸체 기준 다리 anchor 위치.
# X를 줄이면 다리 간격이 좁아지고, Y를 올리면 다리가 몸체에 더 높게 붙는다.
# 현재는 간격을 너무 넓히지 않으면서도 살짝만 좁히고, 다리를 아주 조금 더 위에 보이게 조정한다.
LEG_VISUAL_ANCHOR_X_SCALE = 16.0 / 17.0
LEG_VISUAL_ANCHOR_Y_SCALE = -0.58

# 원본 LunarLander 다리 박스 반너비/반길이.
# 너비를 키우면 다리가 두꺼워지고, 높이를 키우면 다리가 길어진다.
LEG_BOX_HALF_WIDTH_ORIGINAL = 2.0
LEG_BOX_HALF_HEIGHT_ORIGINAL = 8.0

# 조인트 anchor에서 다리 박스 윗면까지의 간격.
# 값을 키우면 다리 몸체가 anchor 아래로 더 멀리 떨어진다.
LEG_TOP_GAP_ORIGINAL = 3.0

# 실제 Box2D 다리 바디의 중심 X 오프셋.
# 값을 줄이면 양쪽 다리 간격이 좁아진다.
LEG_BODY_CENTER_X_ORIGINAL = 16.0
# 실제 Box2D 다리 바디의 중심 Y 오프셋.
# 현재 시작 자세에서 다리 전체를 몸체 쪽으로 살짝 올리고 싶을 때 이 값을 음수로 조금 내린다.
LEG_BODY_CENTER_Y_ORIGINAL = -1.0
# 실제 Box2D 조인트의 localAnchorB Y 좌표.
# 값을 키우면 조인트가 다리 안쪽에서 더 아래에 잡힌다.
LEG_JOINT_ANCHOR_Y_ORIGINAL = 10.5
# reset 시 다리 초기 회전 오프셋.
# 값을 키우면 시작 자세에서 다리가 더 벌어진다.
LEG_INITIAL_ANGLE_OFFSET = 0.05
# 보조 기하/렌더에서 쓰는 기본 다리 벌어짐 각도다.
DEFAULT_LEG_VISUAL_ANGLE = 0.9

# 레거시 커스텀 접촉 경로에서 쓰는 속도 감쇠 계수다.
CONTACT_DAMPING_WITH_LEGS = 0.78
CONTACT_DAMPING_HULL_ONLY = 0.9


@dataclass(slots=True)
class ContactSnapshot:
    """한 step 동안 계산한 내부 접촉 스냅샷.

    Box2D 기반 메인 경로와 예전 커스텀 접촉 경로가 모두 참고하는 중간 구조체다.
    """

    body: BodyState
    hull_contact: bool
    hull_penetration: float
    leg_contacts: np.ndarray
    leg_penetrations: np.ndarray
    leg_normals: np.ndarray
    relative_velocity: np.ndarray
    relative_speed: float
    surface_normal: np.ndarray
    tilt_error: float
    safe_speed: bool
    safe_spin: bool


class _LanderContactListener(contactListener):
    """본체/다리 접촉과 충돌 impulse를 추적하는 Box2D contact listener."""

    def __init__(self) -> None:
        super().__init__()
        self.reset_all()

    def reset_all(self) -> None:
        """Clear persistent contact counters and step-local impulse caches."""
        self.hull_counts: dict[str, int] = defaultdict(int)
        self.leg_counts: list[dict[str, int]] = [defaultdict(int), defaultdict(int)]
        self.begin_step()

    def begin_step(self) -> None:
        """Clear per-step impulse summaries before stepping the Box2D world."""
        self.hull_impulses: dict[str, float] = {}
        self.leg_impulses: list[dict[str, float]] = [{}, {}]

    def BeginContact(self, contact) -> None:  # noqa: N802
        """Increment active contact counters when a fixture pair begins touching."""
        self._update_counts(contact, +1)

    def EndContact(self, contact) -> None:  # noqa: N802
        """Decrement active contact counters when a fixture pair stops touching."""
        self._update_counts(contact, -1)

    def PostSolve(self, contact, impulse) -> None:  # noqa: N802
        """Record the strongest normal impulse observed this step for each contact."""
        ship_part, celestial = self._match_contact(contact.fixtureA.body, contact.fixtureB.body)
        if ship_part is None or celestial is None:
            return
        impulse_value = float(sum(impulse.normalImpulses))
        if impulse_value <= 0.0:
            return
        body_name = celestial["name"]
        if ship_part["type"] == "hull":
            self.hull_impulses[body_name] = max(self.hull_impulses.get(body_name, 0.0), impulse_value)
        else:
            leg_index = int(ship_part["index"])
            self.leg_impulses[leg_index][body_name] = max(
                self.leg_impulses[leg_index].get(body_name, 0.0),
                impulse_value,
            )

    def active_hull_contacts(self) -> dict[str, int]:
        """Return all currently touching celestial bodies for the hull."""
        return {name: count for name, count in self.hull_counts.items() if count > 0}

    def active_leg_contacts(self, leg_index: int) -> dict[str, int]:
        """Return all currently touching celestial bodies for one leg."""
        return {name: count for name, count in self.leg_counts[leg_index].items() if count > 0}

    def _update_counts(self, contact, delta: int) -> None:
        """Apply one begin/end update to the appropriate hull or leg counter map."""
        ship_part, celestial = self._match_contact(contact.fixtureA.body, contact.fixtureB.body)
        if ship_part is None or celestial is None:
            return

        if ship_part["type"] == "hull":
            counter = self.hull_counts
        else:
            counter = self.leg_counts[int(ship_part["index"])]

        body_name = celestial["name"]
        counter[body_name] = max(0, counter.get(body_name, 0) + delta)
        if counter[body_name] == 0:
            counter.pop(body_name, None)

    @staticmethod
    def _match_contact(body_a, body_b) -> tuple[dict[str, object] | None, dict[str, object] | None]:
        """Return `(ship_part, celestial_body)` when the contact is relevant to the lander."""
        data_a = body_a.userData or {}
        data_b = body_b.userData or {}
        if data_a.get("type") == "celestial" and data_b.get("type") in {"hull", "leg"}:
            return data_b, data_a
        if data_b.get("type") == "celestial" and data_a.get("type") in {"hull", "leg"}:
            return data_a, data_b
        return None, None


def _basis(angle: float) -> tuple[np.ndarray, np.ndarray]:
    """우주선 로컬 좌표계의 오른쪽/위쪽 단위벡터를 돌려준다."""
    right = np.array([cos(angle), sin(angle)], dtype=np.float64)
    up = np.array([-sin(angle), cos(angle)], dtype=np.float64)
    return right, up


def _norm(vector: np.ndarray) -> float:
    """2차원 벡터의 길이를 float로 계산한다."""
    return float(np.linalg.norm(vector))


def _unit(vector: np.ndarray) -> np.ndarray:
    """단위벡터를 반환한다. 길이가 거의 0이면 0벡터를 반환한다."""
    length = _norm(vector)
    if length < EPSILON:
        return np.zeros(2, dtype=np.float64)
    return vector / length


def _approach_scalar(current: float, target: float, max_delta: float) -> float:
    """한 step에서 최대 `max_delta`만큼만 목표값으로 접근시킨다."""
    if max_delta <= 0.0:
        return target
    delta = float(target - current)
    if abs(delta) <= max_delta:
        return target
    return current + float(np.sign(delta) * max_delta)


def _cross_2d(a: np.ndarray, b: np.ndarray) -> float:
    """2차원 외적의 z성분 스칼라를 계산한다."""
    return float(a[0] * b[1] - a[1] * b[0])


def _polygon_area(points: list[np.ndarray]) -> float:
    """단순 다각형의 넓이를 절댓값 기준으로 계산한다."""
    if len(points) < 3:
        return 0.0
    vertices = np.asarray(points, dtype=np.float64)
    x = vertices[:, 0]
    y = vertices[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def ship_hull_local_points(radius: float) -> list[np.ndarray]:
    """우주선 몸체 외곽선을 로컬 좌표로 반환한다.

    여기의 비율을 바꾸면 화면에 보이는 몸체 실루엣과 Box2D 충돌 형상이 함께 바뀐다.
    """
    local_points: list[np.ndarray] = [
        np.array([HULL_SIDE_X_SCALE * -radius, HULL_BOTTOM_Y_SCALE * radius], dtype=np.float64),
        np.array([HULL_SIDE_X_SCALE * -radius, HULL_SHOULDER_Y_SCALE * radius], dtype=np.float64),
    ]
    for angle in np.linspace(np.pi, 0.0, HULL_ARC_SAMPLE_COUNT):
        local_points.append(
            np.array(
                [
                    HULL_SIDE_X_SCALE * radius * cos(angle),
                    HULL_ARC_VERTICAL_SCALE * radius * sin(angle) + HULL_SHOULDER_Y_SCALE * radius,
                ],
                dtype=np.float64,
            )
        )
    local_points.extend(
        [
            np.array([HULL_SIDE_X_SCALE * radius, HULL_SHOULDER_Y_SCALE * radius], dtype=np.float64),
            np.array([HULL_SIDE_X_SCALE * radius, HULL_BOTTOM_Y_SCALE * radius], dtype=np.float64),
        ]
    )
    return local_points


def ship_leg_local_anchors(radius: float) -> list[np.ndarray]:
    """다리 anchor의 시각/보조 기하용 로컬 좌표를 반환한다.

    이 함수는 주로 렌더/보조 계산에서 참고한다.
    실제 Box2D 다리 부착 위치는 `_create_leg()`의 anchor 상수를 본다.
    """
    return [
        np.array([LEG_VISUAL_ANCHOR_X_SCALE * -radius, LEG_VISUAL_ANCHOR_Y_SCALE * radius], dtype=np.float64),
        np.array([LEG_VISUAL_ANCHOR_X_SCALE * radius, LEG_VISUAL_ANCHOR_Y_SCALE * radius], dtype=np.float64),
    ]


def ship_leg_half_extents(radius: float) -> np.ndarray:
    """다리 Box2D 박스의 반너비/반길이를 반환한다.

    값이 커질수록 다리가 두꺼워지거나 길어진다.
    """
    scale = radius / LUNAR_LANDER_REFERENCE_RADIUS
    return np.array(
        [
            LEG_BOX_HALF_WIDTH_ORIGINAL * scale,
            LEG_BOX_HALF_HEIGHT_ORIGINAL * scale,
        ],
        dtype=np.float64,
    )


def ship_leg_top_gap(radius: float) -> float:
    """조인트 anchor와 다리 박스 윗면 사이의 간격을 반환한다."""
    scale = radius / LUNAR_LANDER_REFERENCE_RADIUS
    return LEG_TOP_GAP_ORIGINAL * scale


def ship_leg_length(radius: float) -> float:
    """Return the hinge-to-foot distance of one landing leg."""
    half_extents = ship_leg_half_extents(radius)
    return ship_leg_top_gap(radius) + half_extents[1] * 2.0


def ship_default_leg_angle() -> float:
    """직선 아래 방향 대비 기본 다리 벌어짐 각도를 반환한다."""
    return DEFAULT_LEG_VISUAL_ANGLE


def ship_leg_local_segments(radius: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return the default, fully-extended leg center lines in ship-local coordinates."""
    anchors = ship_leg_local_anchors(radius)
    length = ship_leg_length(radius)
    angle = ship_default_leg_angle()
    segments: list[tuple[np.ndarray, np.ndarray]] = []
    for index, anchor in enumerate(anchors):
        side_sign = -1.0 if index == 0 else 1.0
        tip = anchor + np.array(
            [
                side_sign * sin(angle) * length,
                -cos(angle) * length,
            ],
            dtype=np.float64,
        )
        segments.append((anchor, tip))
    return segments


class SolarSystemSimulation:
    """CLI, pygame, Gymnasium이 공통으로 쓰는 결정적 물리 엔진."""

    def __init__(self, scenario: ScenarioConfig):
        """시나리오 사본을 들고 첫 episode를 초기화한다."""
        self.scenario = scenario.clone()
        self.step_count = 0
        self.elapsed_time = 0.0
        self._status = "ready"
        self._reason: str | None = None
        self.ship: ShipState | None = None
        self.last_contact: ContactReport | None = None
        self._rng = np.random.default_rng()
        self._planet_phases: dict[str, float] = {}
        self._stable_body_name: str | None = None
        self._stable_contact_time = 0.0
        self._previous_contact_body: str | None = None
        self._previous_hull_contact = False
        self._previous_leg_contacts = np.zeros(2, dtype=bool)
        self._previous_hull_contact_bodies: set[str] = set()
        self._previous_leg_contact_bodies: list[set[str]] = [set(), set()]
        self._leg_contact_timers = np.zeros(2, dtype=np.float64)
        self._leg_contact_bodies: list[str | None] = [None, None]
        self._torque_angular_velocity = 0.0
        self._contact_listener = _LanderContactListener()
        self._world: b2World | None = None
        self._celestial_bodies: dict[str, object] = {}
        self._hull_body = None
        self._leg_bodies: list[object] = []
        self._leg_joints: list[object] = []
        self._box2d_hull_density = 0.0
        self._box2d_leg_density = 0.0
        self.reset()

    @property
    def dt(self) -> float:
        """시뮬레이션 time step shortcut."""
        return self.scenario.time_step

    def clone(self) -> "SolarSystemSimulation":
        """같은 시나리오 정의로 새 시뮬레이션을 만든다."""
        return SolarSystemSimulation(self.scenario)

    def set_seed(self, seed: int | None) -> None:
        """행성 시작 위상 랜덤화 등에 쓰는 RNG seed를 설정한다."""
        self._rng = np.random.default_rng(seed)

    def current_mass(self) -> float:
        """현재 물리 계산에 쓰는 우주선 질량을 반환한다."""
        return self.scenario.ship.dry_mass

    def _rotation_mode(self) -> str:
        """Normalize the configured rotation mode to one of the supported runtime modes."""
        mode = self.scenario.ship.rotation_control_mode.lower()
        if mode == "torque":
            return "acceleration"
        if mode not in {"constant", "acceleration", "jl_constant"}:
            return "constant"
        return mode

    def _rotation_acceleration_limit(self) -> float:
        """한 step 동안 회전 속도를 얼마나 바꿀 수 있는지 계산한다.

        `angular_thruster_torque`를 회전 응답 세기로 보고, 현재 dry mass로 나눠
        QE의 가속/감속이 한 프레임에 목표 속도로 점프하지 않게 만든다.
        """
        return self.scenario.ship.angular_thruster_torque / max(self.current_mass(), EPSILON)

    def body_states_at(self, time_value: float) -> list[BodyState]:
        """임의 시간에서 태양/행성들의 위치와 속도를 계산한다."""
        states: list[BodyState] = []
        if self.scenario.sun is not None:
            states.append(
                BodyState(
                    config=self.scenario.sun,
                    position=np.zeros(2, dtype=np.float64),
                    velocity=np.zeros(2, dtype=np.float64),
                )
            )
        for body in self.scenario.planets:
            base_phase = self._planet_phases.get(body.name, body.phase if body.phase is not None else 0.0)
            angle = base_phase + (tau * time_value / max(body.orbit_period, EPSILON))
            angular_speed = tau / max(body.orbit_period, EPSILON)
            position = np.array(
                [body.orbit_radius * cos(angle), body.orbit_radius * sin(angle)],
                dtype=np.float64,
            )
            velocity = np.array(
                [
                    -body.orbit_radius * angular_speed * sin(angle),
                    body.orbit_radius * angular_speed * cos(angle),
                ],
                dtype=np.float64,
            )
            states.append(BodyState(config=body, position=position, velocity=velocity))
        return states

    def get_body_state(self, body_name: str, time_value: float | None = None) -> BodyState:
        """현재 또는 지정 시간의 천체 상태 하나를 이름으로 조회한다."""
        reference_time = self.elapsed_time if time_value is None else time_value
        for body in self.body_states_at(reference_time):
            if body.name == body_name:
                return body
        raise KeyError(f"Unknown body state request: {body_name}")

    def reset(self) -> StepResult:
        """source planet 기준으로 새 episode를 시작한다."""
        self.step_count = 0
        self.elapsed_time = 0.0
        self._status = "running"
        self._reason = None
        self._sample_planet_phases()
        self._stable_body_name = None
        self._stable_contact_time = 0.0
        self._previous_contact_body = None
        self._previous_hull_contact = False
        self._previous_leg_contacts = np.zeros(2, dtype=bool)
        self._previous_hull_contact_bodies = set()
        self._previous_leg_contact_bodies = [set(), set()]
        self._leg_contact_timers = np.zeros(2, dtype=np.float64)
        self._leg_contact_bodies = [None, None]
        self._torque_angular_velocity = 0.0
        bodies = self.body_states_at(0.0)
        source_body = self._find_body_state(self.scenario.mission.source_planet, bodies)
        spawn_position, spawn_velocity, spawn_angle = self._spawn_pose(source_body)
        self._create_box2d_world(bodies, spawn_position, spawn_velocity, spawn_angle)
        self.ship = self._build_ship_state(np.zeros(2, dtype=np.float64), 0.0)
        self.last_contact = self._evaluate_box2d_contact(self._collect_body_states())
        return self._build_step_result(bodies, terminated=False, truncated=False, success=False)

    def step(self, action: np.ndarray | list[float] | tuple[float, ...]) -> StepResult:
        """중력과 입력(action)을 반영해 시뮬레이션을 한 step 진행한다."""
        if self.ship is None or self._world is None or self._hull_body is None:
            raise RuntimeError("Simulation must be reset before stepping.")

        clipped_action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        scaled_action, fuel_spent = self._consume_fuel(clipped_action)
        current_bodies = self._update_celestial_bodies(self.elapsed_time)
        previous_velocity = np.asarray(self._hull_body.linearVelocity, dtype=np.float64).copy()
        previous_angular_velocity = float(self._hull_body.angularVelocity)
        rotation_mode = self._rotation_mode()
        # QE 상수 각속도 모드에서는 "목표 각속도"만 정하고, 실제 각속도는
        # 응답 가속도 한계 안에서 그 값을 향해 점진적으로 따라간다.
        commanded_rotation_velocity = (
            (
                float(scaled_action[3] * self.scenario.ship.constant_rotation_speed)
                if abs(scaled_action[3]) > ROTATION_INPUT_DEADZONE
                else 0.0
            )
            if rotation_mode in {"constant", "jl_constant"}
            else None
        )

        # 현재 메인 경로:
        # 1) 행성 위치 동기화
        # 2) 중력 적용
        # 3) 추력 적용
        # 4) 다리 모터 설정
        # 5) Box2D solver가 충돌/조인트/반작용을 계산
        self._contact_listener.begin_step()
        self._apply_gravity_forces(current_bodies)
        self._apply_thrusters(scaled_action)
        self._integrate_leg_motors()
        self._world.Step(self.dt, BOX2D_VELOCITY_ITERATIONS, BOX2D_POSITION_ITERATIONS)
        self._refresh_contact_memory()
        if (
            not self._contact_listener.active_hull_contacts()
            and not any(self._contact_listener.active_leg_contacts(index) for index in range(2))
            and abs(float(scaled_action[2])) <= ROTATION_INPUT_DEADZONE
            and rotation_mode == "constant"
        ):
            self._hull_body.angularVelocity = _approach_scalar(
                float(self._hull_body.angularVelocity),
                float(commanded_rotation_velocity),
                self._rotation_acceleration_limit() * self.dt,
            )
            self._match_airborne_leg_velocities_to_hull()
        elif (
            not self._contact_listener.active_hull_contacts()
            and not any(self._contact_listener.active_leg_contacts(index) for index in range(2))
            and rotation_mode == "jl_constant"
            and np.all(np.abs(scaled_action) <= ROTATION_INPUT_DEADZONE)
        ):
            self._hull_body.angularVelocity = _approach_scalar(
                float(self._hull_body.angularVelocity),
                0.0,
                self.scenario.ship.idle_angular_brake_acceleration * self.dt,
            )
            self._match_airborne_leg_velocities_to_hull()

        self.elapsed_time += self.dt
        self.step_count += 1

        bodies = self._collect_body_states()
        self._record_box2d_contact_impacts()
        contact = self._evaluate_box2d_contact(bodies)
        self.last_contact = contact
        self.ship = self._build_ship_state(previous_velocity, previous_angular_velocity)
        self.ship.fuel = max(0.0, self.ship.fuel - fuel_spent)
        self.ship.last_action = scaled_action

        terminated = False
        truncated = False
        success = False

        if contact is not None:
            if contact.landed and contact.body_name == self.scenario.mission.target_planet:
                self._status = "landed" if self.scenario.rules.terminate_on_success else "landed_stable"
                self._reason = f"Stable landing on {contact.body_name}"
                if self.scenario.rules.terminate_on_success:
                    terminated = True
                    success = True
            elif contact.landed:
                self._status = (
                    "landed_wrong_body"
                    if self.scenario.rules.terminate_on_wrong_body_landing
                    else "landed_stable_wrong_body"
                )
                self._reason = f"Stable landing on non-target body {contact.body_name}"
                if self.scenario.rules.terminate_on_wrong_body_landing:
                    terminated = True
            elif contact.hull_contact:
                self._status = "hull_contact" if self.scenario.rules.terminate_on_hull_failure else "contact"
                self._reason = f"Hull contact with {contact.body_name}"
                if self.scenario.rules.terminate_on_hull_failure:
                    terminated = True
        if _norm(self.ship.position) > self.scenario.world_boundary:
            self._status = "escaped"
            self._reason = "Ship left the configured world boundary"
            if self.scenario.rules.terminate_on_escape:
                terminated = True
        if (
            self.scenario.max_episode_steps > 0
            and self.step_count >= self.scenario.max_episode_steps
            and not terminated
            and self.scenario.rules.terminate_on_timeout
        ):
            truncated = True
            self._status = "timeout"
            self._reason = "Episode reached max_episode_steps"

        return self._build_step_result(
            bodies,
            terminated=terminated,
            truncated=truncated,
            success=success,
        )

    def surface_distance_to(self, body: BodyState, position: np.ndarray | None = None) -> float:
        """우주선과 천체의 표면-표면 거리를 반환한다."""
        if position is None:
            if self._hull_body is None:
                raise RuntimeError("Simulation must be reset before requesting distances.")
            ship_position = np.asarray(self._hull_body.worldCenter, dtype=np.float64)
        else:
            ship_position = position
        return _norm(ship_position - body.position) - body.config.radius - self.scenario.ship.radius

    def ship_vertices(self) -> np.ndarray:
        """현재 본체 폴리곤의 월드 좌표를 반환한다."""
        if self._hull_body is None:
            raise RuntimeError("Simulation must be reset before requesting geometry.")
        fixture = next(iter(self._hull_body.fixtures))
        return np.vstack([np.asarray(self._hull_body.transform * vertex, dtype=np.float64) for vertex in fixture.shape.vertices])

    def leg_segments(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """디버그/보조 계산용 다리 중심축 선분을 반환한다."""
        if not self._leg_bodies:
            raise RuntimeError("Simulation must be reset before requesting geometry.")
        segments: list[tuple[np.ndarray, np.ndarray]] = []
        for leg_body in self._leg_bodies:
            fixture = next(iter(leg_body.fixtures))
            vertices = [np.asarray(leg_body.transform * vertex, dtype=np.float64) for vertex in fixture.shape.vertices]
            center = np.mean(vertices, axis=0)
            major_axis = max(
                (
                    (vertices[i] + vertices[(i + 1) % len(vertices)]) * 0.5 - center
                    for i in range(len(vertices))
                ),
                key=_norm,
            )
            segments.append((center - major_axis, center + major_axis))
        return segments

    def leg_polygons(self) -> list[np.ndarray]:
        """다리 2개의 사각형 꼭짓점 좌표를 반환한다."""
        if not self._leg_bodies:
            raise RuntimeError("Simulation must be reset before requesting geometry.")
        return [
            np.vstack([np.asarray(leg_body.transform * vertex, dtype=np.float64) for vertex in next(iter(leg_body.fixtures)).shape.vertices])
            for leg_body in self._leg_bodies
        ]

    def _build_step_result(
        self,
        bodies: list[BodyState],
        terminated: bool,
        truncated: bool,
        success: bool,
    ) -> StepResult:
        """현재 시뮬레이션 결과를 StepResult로 묶어 반환한다."""
        if self.ship is None:
            raise RuntimeError("Simulation must be reset before building a result.")
        return StepResult(
            ship=self.ship,
            bodies=bodies,
            target_body=self._find_body_state(self.scenario.mission.target_planet, bodies),
            contact=self.last_contact,
            terminated=terminated,
            truncated=truncated,
            success=success,
            status=self._status,
            reason=self._reason,
            step_count=self.step_count,
            elapsed_time=self.elapsed_time,
        )

    def _spawn_pose(self, source_body: BodyState) -> tuple[np.ndarray, np.ndarray, float]:
        """시작 행성 표면 위에 우주선을 배치할 초기 위치/속도/각도를 계산한다."""
        # 착륙 패드 개념은 제거했고, 초기_surface_offset이 곧 시작 표면 각도 역할을 한다.
        source_normal_angle = self.scenario.ship.initial_surface_offset
        source_normal = np.array([cos(source_normal_angle), sin(source_normal_angle)], dtype=np.float64)
        spawn_distance = (
            source_body.config.radius
            + self.scenario.ship.radius
            + self.scenario.ship.initial_altitude
        )
        position = source_body.position + source_normal * spawn_distance
        velocity = source_body.velocity + np.array(self.scenario.ship.initial_relative_velocity, dtype=np.float64)
        angle = wrap_angle(source_normal_angle - np.pi / 2.0 + self.scenario.ship.initial_angle_offset)
        return position, velocity, angle

    def _create_box2d_world(
        self,
        bodies: list[BodyState],
        spawn_position: np.ndarray,
        spawn_velocity: np.ndarray,
        spawn_angle: float,
    ) -> None:
        """천체, 본체, 다리를 포함한 Box2D world를 새로 만든다."""
        self._contact_listener = _LanderContactListener()
        self._world = b2World(gravity=(0.0, 0.0), contactListener=self._contact_listener)
        self._celestial_bodies = {}
        self._leg_bodies = []
        self._leg_joints = []

        # 천체는 충돌 대상 표면이다.
        # 태양은 static body, 행성은 궤도 이동을 위해 kinematic body로 둔다.
        for body in bodies:
            if body.kind == "sun":
                b2_body = self._world.CreateStaticBody(
                    position=tuple(body.position),
                    userData={"type": "celestial", "name": body.name},
                    fixtures=fixtureDef(
                        shape=circleShape(radius=body.config.radius),
                        friction=body.config.surface_friction,
                        restitution=0.0,
                        categoryBits=GROUND_CATEGORY_BITS,
                    ),
                )
            else:
                b2_body = self._world.CreateKinematicBody(
                    position=tuple(body.position),
                    userData={"type": "celestial", "name": body.name},
                    fixtures=fixtureDef(
                        shape=circleShape(radius=body.config.radius),
                        friction=body.config.surface_friction,
                        restitution=0.0,
                        categoryBits=GROUND_CATEGORY_BITS,
                    ),
                )
                b2_body.linearVelocity = tuple(body.velocity)
            self._celestial_bodies[body.name] = b2_body

        # 본체/다리 density는 dry_mass 전체를 비율로 나눠 맞춘다.
        hull_points = ship_hull_local_points(self.scenario.ship.radius)
        hull_area = max(_polygon_area(hull_points), EPSILON)
        leg_half_width, leg_half_height = ship_leg_half_extents(self.scenario.ship.radius)
        leg_area = max((leg_half_width * 2.0) * (leg_half_height * 2.0), EPSILON)
        total_density_area = hull_area + 2.0 * leg_area * LEG_DENSITY_RATIO
        hull_density = self.scenario.ship.dry_mass / max(total_density_area, EPSILON)
        self._box2d_hull_density = hull_density
        self._box2d_leg_density = hull_density * LEG_DENSITY_RATIO
        self._hull_body = self._world.CreateDynamicBody(
            position=tuple(spawn_position),
            angle=spawn_angle,
            linearVelocity=tuple(spawn_velocity),
            linearDamping=self.scenario.ship.linear_damping,
            angularDamping=self.scenario.ship.angular_damping,
            bullet=True,
            userData={"type": "hull"},
            fixtures=fixtureDef(
                shape=polygonShape(vertices=[tuple(point) for point in hull_points]),
                density=hull_density,
                friction=SURFACE_FRICTION,
                restitution=0.0,
                categoryBits=HULL_CATEGORY_BITS,
                maskBits=GROUND_CATEGORY_BITS,
            ),
        )

        lower = self.scenario.ship.leg_joint_lower_angle
        for index in range(2):
            leg_body, joint = self._create_leg(index, lower)
            self._leg_bodies.append(leg_body)
            self._leg_joints.append(joint)

    def _create_leg(self, leg_index: int, spread_angle: float):
        """다리 하나와 그 다리를 붙이는 revolute joint를 만든다.

        여기 숫자들이 "다리 간격", "다리 조인트 위치", "초기 다리 각도"를 결정한다.
        가장 자주 튜닝하는 위치다.
        """
        if self._world is None or self._hull_body is None:
            raise RuntimeError("World and hull must exist before creating legs.")

        original_i = -1.0 if leg_index == 0 else 1.0
        scale = self.scenario.ship.radius / LUNAR_LANDER_REFERENCE_RADIUS
        half_width, half_height = ship_leg_half_extents(self.scenario.ship.radius)
        anchor_a_local = np.zeros(2, dtype=np.float64)
        # anchor_b_local:
        #   다리 바디 내부에서 조인트가 어느 지점에 걸리는지 결정한다.
        #   x를 줄이면 조인트 기준 다리 간격도 함께 좁아진다.
        #   y를 키우면 다리 안쪽의 더 아래 지점에 조인트가 걸린다.
        anchor_b_local = np.array(
            [original_i * LEG_BODY_CENTER_X_ORIGINAL * scale, LEG_JOINT_ANCHOR_Y_ORIGINAL * scale],
            dtype=np.float64,
        )
        # 원본 LunarLander처럼 다리 바디 중심은 본체 좌우 바깥쪽에 두고,
        # 조인트가 solver 안에서 다리 자세를 잡도록 둔다.
        center_local = np.array(
            [-original_i * LEG_BODY_CENTER_X_ORIGINAL * scale, 0.0],
            dtype=np.float64,
        )
        leg_angle = float(self._hull_body.angle + original_i * spread_angle)
        hull_right, hull_up = _basis(float(self._hull_body.angle))
        center_world = (
            np.asarray(self._hull_body.worldCenter, dtype=np.float64)
            + hull_right * center_local[0]
            + hull_up * center_local[1]
        )
        leg_body = self._world.CreateDynamicBody(
            position=tuple(center_world),
            angle=leg_angle,
            linearVelocity=tuple(self._hull_body.linearVelocity),
            linearDamping=self.scenario.ship.linear_damping,
            angularDamping=max(self.scenario.ship.angular_damping, self.scenario.ship.leg_joint_damping),
            bullet=True,
            userData={"type": "leg", "index": leg_index},
            fixtures=fixtureDef(
                shape=polygonShape(box=(half_width, half_height)),
                density=max(self._box2d_leg_density, EPSILON),
                friction=self.scenario.ship.leg_friction,
                restitution=0.0,
                categoryBits=LEG_CATEGORY_BITS,
                maskBits=GROUND_CATEGORY_BITS,
            ),
        )

        joint_def = revoluteJointDef(
            bodyA=self._hull_body,
            bodyB=leg_body,
            localAnchorA=tuple(anchor_a_local),
            localAnchorB=tuple(anchor_b_local),
            enableMotor=True,
            enableLimit=True,
            maxMotorTorque=self.scenario.ship.leg_joint_max_torque,
            motorSpeed=original_i * self.scenario.ship.leg_joint_motor_speed,
            lowerAngle=(
                self.scenario.ship.leg_joint_lower_angle
                if leg_index == 0
                else -self.scenario.ship.leg_joint_upper_angle
            ),
            upperAngle=(
                self.scenario.ship.leg_joint_upper_angle
                if leg_index == 0
                else -self.scenario.ship.leg_joint_lower_angle
            ),
        )
        joint = self._world.CreateJoint(joint_def)
        return leg_body, joint

    def _update_celestial_bodies(self, time_value: float) -> list[BodyState]:
        """스크립트로 계산한 천체 위치/속도를 Box2D body에 동기화한다."""
        states = self.body_states_at(time_value)
        for state in states:
            body = self._celestial_bodies.get(state.name)
            if body is None:
                continue
            body.position = tuple(state.position)
            body.linearVelocity = tuple(state.velocity)
        return states

    def _collect_body_states(self) -> list[BodyState]:
        """현재 Box2D 천체 상태를 공용 BodyState 형식으로 읽어온다."""
        states: list[BodyState] = []
        for config in self.scenario.all_bodies():
            body = self._celestial_bodies[config.name]
            states.append(
                BodyState(
                    config=config,
                    position=np.asarray(body.position, dtype=np.float64).copy(),
                    velocity=np.asarray(body.linearVelocity, dtype=np.float64).copy(),
                )
            )
        return states

    def _apply_gravity_forces(self, bodies: list[BodyState]) -> None:
        """본체 중심에서 계산한 중력 벡터를 본체와 다리에 동일하게 적용한다.

        원본 LunarLander의 전역 중력과 비슷한 느낌을 내기 위해,
        본체/다리마다 위치별로 다른 중력을 계산하지 않고 하나의 공통 가속도를 쓴다.
        """
        if self._hull_body is None:
            return
        acceleration = self._gravity_acceleration(
            bodies,
            np.asarray(self._hull_body.worldCenter, dtype=np.float64),
        )
        for dynamic_body in [self._hull_body, *self._leg_bodies]:
            if dynamic_body is None:
                continue
            force = tuple(dynamic_body.mass * acceleration)
            dynamic_body.ApplyForceToCenter(force, True)

    def _apply_thrusters(self, action: np.ndarray) -> None:
        """추력을 Box2D 본체(hull)에 직접 적용한다.

        다리는 추력을 직접 받지 않고, 본체와 조인트를 통해 간접적으로 끌려간다.
        """
        if self._hull_body is None:
            return
        rotation_mode = self._rotation_mode()
        right, up = _basis(float(self._hull_body.angle))
        center = np.asarray(self._hull_body.worldCenter, dtype=np.float64)

        if action[0] != 0.0:
            point = center - up * (self.scenario.ship.radius * MAIN_ENGINE_NOZZLE_OFFSET_SCALE)
            force = tuple(up * action[0] * self.scenario.ship.main_thruster_force)
            self._hull_body.ApplyForce(force, tuple(point), True)
        if action[1] != 0.0:
            self._hull_body.ApplyForceToCenter(
                tuple(right * action[1] * self.scenario.ship.lateral_thruster_force),
                True,
            )
        if action[2] != 0.0:
            # J/L은 "측면 이동 + 회전"을 동시에 보장해야 하므로,
            # 선형 힘과 회전 효과를 몸체 기하에서 분리해 적용한다.
            # 이렇게 하면 몸체 길이나 외형이 바뀌어도 J/L의 이동 감각은 유지되고,
            # 회전도 레버암 길이에 덜 의존한다.
            self._hull_body.ApplyForceToCenter(
                tuple(-right * action[2] * self.scenario.ship.offset_thruster_force),
                True,
            )
            # offset_thruster_torque는 여기서 "회전 세기"로 사용한다.
            # 현재 hull의 관성모멘트를 곱해 주어, 몸체 형상이 바뀌어도
            # 각가속도 체감이 크게 흔들리지 않게 맞춘다.
            self._hull_body.ApplyTorque(
                float(action[2] * self.scenario.ship.offset_thruster_torque * self._hull_body.inertia),
                True,
            )

        if rotation_mode in {"constant", "jl_constant"} and abs(action[3]) > ROTATION_INPUT_DEADZONE:
            self._hull_body.angularVelocity = float(action[3] * self.scenario.ship.constant_rotation_speed)
        elif rotation_mode == "acceleration" and abs(action[3]) > ROTATION_INPUT_DEADZONE:
            # acceleration 모드에서는 Q/E가 직접 각속도를 누적시킨다.
            # angular_thruster_torque를 "각가속도 세기"로 사용해 기하 변화에 덜 민감하게 둔다.
            self._hull_body.angularVelocity += float(action[3] * self._rotation_acceleration_limit() * self.dt)

    def _integrate_leg_motors(self) -> None:
        """매 step마다 다리 조인트 motor/limit 값을 현재 설정으로 다시 넣어준다.

        실제 다리 복원 토크는 Box2D가 joint motor로 계산한다.
        그래서 아래 네 값이 다리 감각에 바로 영향을 준다.
        - lowerAngle: 다리가 최소로 접힌 각도
        - upperAngle: 다리가 최대한 벌어질 수 있는 각도
        - motorSpeed: 원래 자세로 돌아가려는 속도
        - maxMotorTorque: 그 속도를 만들기 위해 쓸 수 있는 최대 토크
        """
        for leg_index, joint in enumerate(self._leg_joints):
            original_i = -1.0 if leg_index == 0 else 1.0
            joint.enableLimit = True
            joint.enableMotor = True
            joint.lowerAngle = (
                self.scenario.ship.leg_joint_lower_angle
                if leg_index == 0
                else -self.scenario.ship.leg_joint_upper_angle
            )
            joint.upperAngle = (
                self.scenario.ship.leg_joint_upper_angle
                if leg_index == 0
                else -self.scenario.ship.leg_joint_lower_angle
            )
            joint.motorSpeed = original_i * self.scenario.ship.leg_joint_motor_speed
            joint.maxMotorTorque = self.scenario.ship.leg_joint_max_torque

    def _refresh_contact_memory(self) -> None:
        """다리 접촉 표시가 한 프레임씩 깜빡이지 않도록 grace time을 준다."""
        for leg_index in range(2):
            active_contacts = self._contact_listener.active_leg_contacts(leg_index)
            if active_contacts:
                self._leg_contact_bodies[leg_index] = self._dominant_contact_name(
                    active_contacts,
                    self._contact_listener.leg_impulses[leg_index],
                )
                self._leg_contact_timers[leg_index] = LEG_CONTACT_GRACE_TIME
                continue
            self._leg_contact_timers[leg_index] = max(0.0, self._leg_contact_timers[leg_index] - self.dt)
            if self._leg_contact_timers[leg_index] <= 0.0:
                self._leg_contact_bodies[leg_index] = None

    def _match_airborne_leg_velocities_to_hull(self) -> None:
        """공중에서는 다리 자세를 강제로 스냅하지 않고, 잔류 상대 운동만 줄인다.

        이전 구현은 다리 위치/각도를 휴식 자세로 직접 되돌려서 화면상 다리가
        안쪽으로 말리는 부작용이 있었다. 지금은 다리 pose는 그대로 두고,
        body 속도만 hull의 강체 운동과 맞춰 조인트를 통한 재회전만 줄인다.
        """
        if self._hull_body is None or not self._leg_bodies:
            return

        hull_center = np.asarray(self._hull_body.worldCenter, dtype=np.float64)
        hull_velocity = np.asarray(self._hull_body.linearVelocity, dtype=np.float64)
        hull_angle = float(self._hull_body.angle)
        hull_angular_velocity = float(self._hull_body.angularVelocity)

        for leg_body in self._leg_bodies:
            offset = np.asarray(leg_body.worldCenter, dtype=np.float64) - hull_center
            rigid_velocity = hull_velocity + hull_angular_velocity * np.array(
                [-offset[1], offset[0]],
                dtype=np.float64,
            )
            leg_body.linearVelocity = tuple(rigid_velocity)
            leg_body.angularVelocity = hull_angular_velocity

    def _build_ship_state(self, previous_velocity: np.ndarray, previous_angular_velocity: float) -> ShipState:
        """Box2D 본체/다리 상태를 프로젝트 공용 ShipState로 변환한다."""
        if self._hull_body is None:
            raise RuntimeError("Simulation must be reset before reading ship state.")

        position = np.asarray(self._hull_body.worldCenter, dtype=np.float64).copy()
        velocity = np.asarray(self._hull_body.linearVelocity, dtype=np.float64).copy()
        acceleration = (velocity - previous_velocity) / max(self.dt, EPSILON)
        angular_velocity = float(self._hull_body.angularVelocity)
        angular_acceleration = (angular_velocity - previous_angular_velocity) / max(self.dt, EPSILON)
        leg_contacts = np.array(
            [1.0 if self._leg_contact_bodies[index] is not None else 0.0 for index in range(2)],
            dtype=np.float64,
        )
        leg_angles = np.array([float(abs(joint.angle)) for joint in self._leg_joints], dtype=np.float64)
        leg_angular_velocities = np.array([float(joint.speed) for joint in self._leg_joints], dtype=np.float64)
        right, up = _basis(float(self._hull_body.angle))
        return ShipState(
            position=position,
            velocity=velocity,
            acceleration=acceleration,
            angle=wrap_angle(float(self._hull_body.angle)),
            angular_velocity=angular_velocity,
            angular_acceleration=angular_acceleration,
            rotation_direction=float(np.sign(angular_velocity)),
            local_velocity=np.array([np.dot(velocity, right), np.dot(velocity, up)], dtype=np.float64),
            local_acceleration=np.array([np.dot(acceleration, right), np.dot(acceleration, up)], dtype=np.float64),
            leg_contacts=leg_contacts,
            leg_angles=np.clip(
                leg_angles,
                self.scenario.ship.leg_joint_lower_angle,
                self.scenario.ship.leg_joint_upper_angle,
            ),
            leg_angular_velocities=leg_angular_velocities,
            fuel=self.ship.fuel if self.ship is not None else self.scenario.ship.fuel_capacity,
            current_mass=self.scenario.ship.dry_mass,
            cumulative_hull_impact=self.ship.cumulative_hull_impact if self.ship is not None else 0.0,
            cumulative_leg_impacts=(
                self.ship.cumulative_leg_impacts.copy()
                if self.ship is not None
                else np.zeros(2, dtype=np.float64)
            ),
            cumulative_total_impact=(
                self.ship.cumulative_total_impact
                if self.ship is not None
                else 0.0
            ),
        )

    def _evaluate_box2d_contact(self, bodies: list[BodyState]) -> ContactReport | None:
        """현재 Box2D 접촉 상태를 ContactReport로 해석한다.

        여기서는:
        - 어느 천체와 닿았는지
        - 본체가 닿았는지
        - 두 다리가 같은 천체를 지지하는지
        - 충분히 느리고 안정적인지
        를 보고 착륙 가능 여부를 판단한다.
        """
        if self._hull_body is None:
            return None

        bodies_by_name = {body.name: body for body in bodies}
        hull_contacts = self._contact_listener.active_hull_contacts()
        leg_primary = self._leg_contact_bodies.copy()

        body_name = None
        if hull_contacts:
            body_name = self._dominant_contact_name(hull_contacts, self._contact_listener.hull_impulses)
        elif leg_primary[0] and leg_primary[0] == leg_primary[1]:
            body_name = leg_primary[0]
        else:
            body_name = leg_primary[0] or leg_primary[1]

        if body_name is None:
            self._stable_body_name = None
            self._stable_contact_time = 0.0
            return None

        body = bodies_by_name[body_name]
        relative_velocity = np.asarray(self._hull_body.linearVelocity, dtype=np.float64) - body.velocity
        relative_speed = _norm(relative_velocity)
        surface_normal = _unit(np.asarray(self._hull_body.worldCenter, dtype=np.float64) - body.position)
        ship_up = _basis(float(self._hull_body.angle))[1]
        tilt_error = acos(float(np.clip(np.dot(ship_up, surface_normal), -1.0, 1.0)))
        supporting_leg_count = int(sum(1 for name in leg_primary if name == body_name))
        attached_leg_count = len(self._leg_bodies)
        hull_contact = body_name in hull_contacts
        safe_speed = relative_speed <= min(body.config.safe_landing_speed, LANDING_REST_LINEAR_SPEED_MAX)
        safe_spin = abs(float(self._hull_body.angularVelocity)) <= min(body.config.safe_angular_speed, LANDING_REST_ANGULAR_SPEED_MAX)
        can_settle = (
            body.kind == "planet"
            and supporting_leg_count >= attached_leg_count
            and not hull_contact
            and safe_speed
            and safe_spin
        )
        if can_settle and body_name == self._stable_body_name:
            self._stable_contact_time += self.dt
        elif can_settle:
            self._stable_body_name = body_name
            self._stable_contact_time = self.dt
        else:
            self._stable_body_name = None
            self._stable_contact_time = 0.0

        return ContactReport(
            body_name=body_name,
            relative_speed=relative_speed,
            angular_speed=abs(float(self._hull_body.angularVelocity)),
            tilt_error=tilt_error,
            safe_speed=safe_speed,
            safe_spin=safe_spin,
            landed=can_settle and self._stable_contact_time >= self.scenario.rules.landing_hold_time,
            hull_contact=hull_contact,
            stable_time=self._stable_contact_time,
        )

    def _record_box2d_contact_impacts(self) -> None:
        """새로 시작된 접촉 이벤트의 impulse를 누적 충격량으로 기록한다."""
        if self.ship is None:
            return
        current_hull_contacts = set(self._contact_listener.active_hull_contacts())
        for body_name in current_hull_contacts - self._previous_hull_contact_bodies:
            impulse = self._contact_listener.hull_impulses.get(body_name, 0.0)
            self.ship.cumulative_hull_impact += impulse

        for leg_index in range(2):
            current_leg_contacts = set(self._contact_listener.active_leg_contacts(leg_index))
            for body_name in current_leg_contacts - self._previous_leg_contact_bodies[leg_index]:
                impulse = self._contact_listener.leg_impulses[leg_index].get(body_name, 0.0)
                self.ship.cumulative_leg_impacts[leg_index] += impulse
            self._previous_leg_contact_bodies[leg_index] = current_leg_contacts

        self.ship.cumulative_total_impact = float(
            self.ship.cumulative_hull_impact + np.sum(self.ship.cumulative_leg_impacts)
        )
        self._previous_hull_contact_bodies = current_hull_contacts

    @staticmethod
    def _dominant_contact_name(counts: dict[str, int], impulses: dict[str, float]) -> str | None:
        """여러 접촉이 겹치면 impulse가 가장 큰 천체를 대표 접촉으로 고른다."""
        if not counts:
            return None
        return max(counts, key=lambda name: (impulses.get(name, 0.0), counts.get(name, 0), name))

    def _leg_axis(self, ship_angle: float, leg_index: int, spread_angle: float) -> np.ndarray:
        """지정한 다리 각도에서 다리의 긴 축 방향 벡터를 구한다."""
        right, up = _basis(ship_angle)
        side_sign = -1.0 if leg_index == 0 else 1.0
        return _unit(side_sign * right * sin(spread_angle) - up * cos(spread_angle))

    def _consume_fuel(self, action: np.ndarray) -> tuple[np.ndarray, float]:
        """남은 연료량에 맞춰 action을 줄이고, 이번 step 연료 사용량을 계산한다."""
        if self.ship is None:
            return action, 0.0
        demand = (
            abs(action[0]) * FUEL_WEIGHT_MAIN
            + abs(action[1]) * FUEL_WEIGHT_LATERAL
            + abs(action[2]) * FUEL_WEIGHT_OFFSET
            + abs(action[3]) * FUEL_WEIGHT_ROTATION
        )
        requested_fuel = self.scenario.ship.fuel_burn_rate * demand * self.dt
        if requested_fuel <= EPSILON or self.ship.fuel <= EPSILON:
            return np.zeros_like(action), 0.0
        if requested_fuel <= self.ship.fuel:
            return action, requested_fuel
        scale = self.ship.fuel / requested_fuel
        return action * scale, self.ship.fuel

    def _gravity_acceleration(self, bodies: list[BodyState], position: np.ndarray) -> np.ndarray:
        """모든 천체가 만드는 중력 가속도를 합산한다."""
        total = np.zeros(2, dtype=np.float64)
        for body in bodies:
            offset = body.position - position
            distance = _norm(offset)
            if distance < EPSILON:
                continue
            # 행성 중심에 너무 가까운 곳에서 가속도가 발산하지 않도록 softening을 둔다.
            softened_distance = max(distance, body.config.radius * GRAVITY_SOFTENING_RADIUS_SCALE)
            total += (
                body.config.gravity_parameter
                / (softened_distance * softened_distance)
            ) * (offset / softened_distance)
        return total

    def _thrust_acceleration(self, action: np.ndarray) -> tuple[np.ndarray, float]:
        """4차원 입력을 선형/각가속도로 바꾸는 보조 함수다.

        현재 메인 Box2D step 경로에서는 직접 쓰이지 않고,
        예전 커스텀 계산식 비교용/보조용으로 남아 있다.
        """
        if self.ship is None:
            return np.zeros(2, dtype=np.float64), 0.0
        mass = max(self.current_mass(), EPSILON)
        inertia = 0.5 * mass * self.scenario.ship.radius * self.scenario.ship.radius
        right, up = _basis(self.ship.angle)
        total_force = (
            up * action[0] * self.scenario.ship.main_thruster_force
            + right * action[1] * self.scenario.ship.lateral_thruster_force
            - right * action[2] * self.scenario.ship.offset_thruster_force
        )
        # 메인 Box2D 경로와 같은 의미를 유지하기 위해,
        # 오프셋 회전 세기는 관성모멘트를 곱한 등가 토크로 본다.
        total_torque = action[2] * self.scenario.ship.offset_thruster_torque * inertia
        return total_force / mass, total_torque / max(inertia, EPSILON)

    def _rotation_command_velocity(self, action: np.ndarray) -> float:
        """Q/E 입력으로 만들 목표 각속도를 계산한다."""
        if self._rotation_mode() not in {"constant", "jl_constant"}:
            return float(self.ship.angular_velocity) if self.ship is not None else 0.0
        if abs(action[3]) <= ROTATION_INPUT_DEADZONE:
            return 0.0
        return float(action[3] * self.scenario.ship.constant_rotation_speed)

    def _rotation_control_acceleration(self, rotation_command_velocity: float) -> float:
        """직접 각속도 제어가 만드는 등가 각가속도를 계산한다.

        현재 메인 Box2D 경로에서는 직접 쓰이지 않고, 레거시 보조 함수다.
        """
        return (rotation_command_velocity - self.ship.angular_velocity) / max(self.dt, EPSILON)

    def _sync_torque_angular_velocity(self, rotation_command_velocity: float) -> None:
        """예전 토크 기반 회전 계산과 직접 각속도 제어를 분리해 보관하던 레거시 함수다."""
        if self.ship is None:
            return
        self._torque_angular_velocity = self.ship.angular_velocity - rotation_command_velocity

    def _integrate_leg_joints(self) -> None:
        """커스텀 다리 적분 경로.

        현재 메인 `step()`은 Box2D 다리 조인트를 쓰므로 이 경로는 직접 호출되지 않는다.
        다만 예전 커스텀 모델과 비교/디버깅용으로 남겨둔다.
        """
        if self.ship is None:
            return
        config = self.scenario.ship
        max_acceleration = config.leg_joint_max_torque / max(self._leg_inertia(), EPSILON)
        for index in range(2):
            desired_speed = (
                -config.leg_joint_motor_speed
                if self.ship.leg_angles[index] > config.leg_joint_lower_angle + LEG_ANGLE_EPSILON
                else 0.0
            )
            angular_acceleration = (desired_speed - self.ship.leg_angular_velocities[index]) * LEG_MOTOR_RESPONSE
            angular_acceleration -= config.leg_joint_damping * self.ship.leg_angular_velocities[index]
            angular_acceleration = float(np.clip(angular_acceleration, -max_acceleration, max_acceleration))
            self.ship.leg_angular_velocities[index] += angular_acceleration * self.dt
            self.ship.leg_angles[index] += self.ship.leg_angular_velocities[index] * self.dt
            self._clamp_leg_joint(index)

    def _contact_snapshot(self, bodies: list[BodyState]) -> ContactSnapshot | None:
        """커스텀 접촉 판정용 스냅샷을 만든다.

        현재 메인 `step()`은 `_evaluate_box2d_contact()`를 사용한다.
        이 함수는 레거시/비교용 접촉 경로다.
        """
        if self.ship is None:
            return None

        closest_body: BodyState | None = None
        closest_penetration = -np.inf
        chosen_leg_contacts = np.zeros(2, dtype=np.float64)
        chosen_leg_penetrations = np.zeros(2, dtype=np.float64)
        chosen_leg_normals = np.zeros((2, 2), dtype=np.float64)
        chosen_hull_penetration = 0.0

        for body in bodies:
            ship_distance = _norm(self.ship.position - body.position)
            hull_penetration = body.config.radius + self.scenario.ship.radius - ship_distance
            leg_penetrations = np.zeros(2, dtype=np.float64)
            leg_normals = np.zeros((2, 2), dtype=np.float64)
            for index in range(2):
                penetration, normal = self._leg_circle_penetration(body, index)
                leg_penetrations[index] = penetration
                leg_normals[index] = normal
            leg_contacts = np.array(
                [
                    float(leg_penetrations[0] > 0.0),
                    float(leg_penetrations[1] > 0.0),
                ],
                dtype=np.float64,
            )
            combined_penetration = max(hull_penetration, float(np.max(leg_penetrations)))
            if combined_penetration > closest_penetration and (hull_penetration > 0.0 or leg_contacts.sum() > 0.0):
                closest_penetration = combined_penetration
                closest_body = body
                chosen_leg_contacts = leg_contacts
                chosen_leg_penetrations = leg_penetrations
                chosen_leg_normals = leg_normals
                chosen_hull_penetration = max(0.0, hull_penetration)

        if closest_body is None:
            self.ship.leg_contacts = np.zeros(2, dtype=np.float64)
            return None

        relative_velocity = self.ship.velocity - closest_body.velocity
        relative_speed = _norm(relative_velocity)
        ship_up = _basis(self.ship.angle)[1]
        if chosen_leg_contacts.sum() > 0.0:
            surface_normal = _unit(np.sum(chosen_leg_normals[chosen_leg_contacts > 0.0], axis=0))
        else:
            surface_normal = _unit(self.ship.position - closest_body.position)
        dot_value = float(np.clip(np.dot(ship_up, surface_normal), -1.0, 1.0))
        tilt_error = acos(dot_value)
        safe_speed = relative_speed <= min(closest_body.config.safe_landing_speed, LANDING_REST_LINEAR_SPEED_MAX)
        safe_spin = abs(self.ship.angular_velocity) <= min(
            closest_body.config.safe_angular_speed,
            LANDING_REST_ANGULAR_SPEED_MAX,
        )
        self.ship.leg_contacts = chosen_leg_contacts
        non_planet_leg_contact = closest_body.kind != "planet" and chosen_leg_contacts.sum() > 0.0
        return ContactSnapshot(
            body=closest_body,
            hull_contact=chosen_hull_penetration > 0.0 or non_planet_leg_contact,
            hull_penetration=chosen_hull_penetration,
            leg_contacts=chosen_leg_contacts,
            leg_penetrations=chosen_leg_penetrations,
            leg_normals=chosen_leg_normals,
            relative_velocity=relative_velocity,
            relative_speed=relative_speed,
            surface_normal=surface_normal,
            tilt_error=tilt_error,
            safe_speed=safe_speed,
            safe_spin=safe_spin,
        )

    def _evaluate_contact(self, bodies: list[BodyState]) -> ContactReport | None:
        """레거시 커스텀 접촉 경로의 공개 요약 함수다."""
        return self._evaluate_contact_from_snapshot(self._contact_snapshot(bodies))

    def _evaluate_contact_from_snapshot(self, snapshot: ContactSnapshot | None) -> ContactReport | None:
        """레거시 ContactSnapshot을 외부용 ContactReport로 바꾼다."""
        if snapshot is None:
            self._stable_body_name = None
            self._stable_contact_time = 0.0
            return None

        attached_leg_count = len(self._leg_bodies) if self._leg_bodies else 2
        supporting_leg_count = int(np.count_nonzero(snapshot.leg_contacts > 0.5))
        can_settle = (
            snapshot.body.kind == "planet"
            and snapshot.safe_speed
            and snapshot.safe_spin
            and not snapshot.hull_contact
            and attached_leg_count > 0
            and supporting_leg_count >= attached_leg_count
        )
        if can_settle and snapshot.body.name == self._stable_body_name:
            self._stable_contact_time += self.dt
        elif can_settle:
            self._stable_body_name = snapshot.body.name
            self._stable_contact_time = self.dt
        else:
            self._stable_body_name = None
            self._stable_contact_time = 0.0

        landed = can_settle and self._stable_contact_time >= self.scenario.rules.landing_hold_time
        return ContactReport(
            body_name=snapshot.body.name,
            relative_speed=snapshot.relative_speed,
            angular_speed=abs(self.ship.angular_velocity),
            tilt_error=snapshot.tilt_error,
            safe_speed=snapshot.safe_speed,
            safe_spin=snapshot.safe_spin,
            landed=landed,
            hull_contact=snapshot.hull_contact,
            stable_time=self._stable_contact_time,
        )

    def _resolve_contact(self, snapshot: ContactSnapshot | None) -> None:
        """레거시 커스텀 충돌 응답.

        현재 메인 경로는 Box2D solver가 충돌 응답을 담당하므로 직접 쓰이지 않는다.
        """
        if self.ship is None or snapshot is None:
            return

        normal = snapshot.surface_normal
        relative_velocity = self.ship.velocity - snapshot.body.velocity
        inward_speed = float(np.dot(relative_velocity, normal))
        tangential = relative_velocity - normal * inward_speed
        clamped_normal = normal * max(0.0, inward_speed)
        contact_damping = (
            CONTACT_DAMPING_WITH_LEGS
            if snapshot.leg_contacts.sum() >= 1.0
            else CONTACT_DAMPING_HULL_ONLY
        )
        self.ship.velocity = snapshot.body.velocity + clamped_normal + tangential * contact_damping

        correction = max(snapshot.hull_penetration, float(np.max(snapshot.leg_penetrations)))
        if correction > 0.0:
            self.ship.position = self.ship.position + normal * (correction + POSITION_EPSILON)

        self._compress_leg_joints(snapshot)
        self._apply_leg_contact_torque(snapshot)

        if snapshot.hull_contact:
            self.ship.angular_velocity *= 0.72
        elif snapshot.leg_contacts.sum() >= 1.0:
            self.ship.angular_velocity *= 0.64 if snapshot.leg_contacts.sum() >= 2.0 else 0.92

    def _apply_contact_damage(self, snapshot: ContactSnapshot | None) -> None:
        """레거시 커스텀 접촉 경로에서 hull 충격 총량을 누적한다."""
        if self.ship is None or snapshot is None:
            self._previous_contact_body = None
            self._previous_hull_contact = False
            self._previous_leg_contacts = np.zeros(2, dtype=bool)
            return

        current_body_name = snapshot.body.name
        new_hull_hit = snapshot.hull_contact and (
            self._previous_contact_body != current_body_name or not self._previous_hull_contact
        )
        if new_hull_hit:
            impact_speed = max(0.0, -float(np.dot(snapshot.relative_velocity, snapshot.surface_normal)))
            impact_energy = 0.5 * self.current_mass() * impact_speed * impact_speed
            self.ship.cumulative_hull_impact += impact_energy
            self.ship.cumulative_total_impact = float(
                self.ship.cumulative_hull_impact + np.sum(self.ship.cumulative_leg_impacts)
            )

        self._remember_contact(snapshot)

    def _remember_contact(self, snapshot: ContactSnapshot) -> None:
        """다음 프레임에서 '새 충돌인지' 판단하기 위해 접촉 상태를 저장한다."""
        self._previous_contact_body = snapshot.body.name
        self._previous_hull_contact = snapshot.hull_contact
        self._previous_leg_contacts = snapshot.leg_contacts.astype(bool)

    def _compress_leg_joints(self, snapshot: ContactSnapshot) -> None:
        """레거시 커스텀 다리 압축 모델.

        현재 메인 경로는 Box2D 조인트가 다리 반응을 계산한다.
        """
        if self.ship is None:
            return
        for index, leg_contact in enumerate(snapshot.leg_contacts):
            if leg_contact <= 0.0:
                continue
            compression = snapshot.leg_penetrations[index] / max(ship_leg_length(self.scenario.ship.radius), EPSILON)
            inward_angle_change = (
                compression * LEG_CONTACT_COMPRESSION_GAIN
                + self._leg_impact_speed(snapshot.body, index) * LEG_CONTACT_SPEED_GAIN
            )
            if inward_angle_change <= EPSILON:
                continue
            next_angle = max(
                self.ship.leg_angles[index],
                min(self.scenario.ship.leg_joint_upper_angle, self.ship.leg_angles[index] + inward_angle_change),
            )
            angle_delta = next_angle - self.ship.leg_angles[index]
            self.ship.leg_angles[index] = next_angle
            self.ship.leg_angular_velocities[index] = max(
                self.ship.leg_angular_velocities[index],
                angle_delta / max(self.dt, EPSILON),
            )
            self._clamp_leg_joint(index)

    def _apply_leg_contact_torque(self, snapshot: ContactSnapshot) -> None:
        """Turn off-center leg contacts into angular velocity changes on the hull."""
        if self.ship is None or snapshot.leg_contacts.sum() <= 0.0:
            return

        mass = max(self.current_mass(), EPSILON)
        inertia = max(0.5 * mass * self.scenario.ship.radius * self.scenario.ship.radius, EPSILON)
        angular_delta = 0.0

        for index, leg_contact in enumerate(snapshot.leg_contacts):
            if leg_contact <= 0.0:
                continue

            contact_point, contact_normal, _ = self._leg_circle_contact(snapshot.body, index)
            lever = contact_point - self.ship.position
            contact_velocity = self._leg_tip_velocity(index) - snapshot.body.velocity
            inward_speed = max(0.0, -float(np.dot(contact_velocity, contact_normal)))
            if inward_speed <= EPSILON:
                continue

            normal_leverage = _cross_2d(lever, contact_normal)
            effective_mass = (1.0 / mass) + (normal_leverage * normal_leverage) / inertia
            impulse = inward_speed / max(effective_mass, EPSILON)
            angular_delta += (normal_leverage * impulse) / inertia

        self.ship.angular_velocity += angular_delta

    def _leg_inertia(self) -> float:
        """Approximate one leg as a box body hinged near the hull."""
        if self._leg_bodies:
            leg_mass = max(EPSILON, float(self._leg_bodies[0].mass))
        else:
            half_extents = ship_leg_half_extents(self.scenario.ship.radius)
            leg_area = max((half_extents[0] * 2.0) * (half_extents[1] * 2.0), EPSILON)
            leg_mass = max(EPSILON, leg_area * max(self._box2d_leg_density, EPSILON))
        width, height = ship_leg_half_extents(self.scenario.ship.radius) * 2.0
        return leg_mass * (width * width + height * height) / 12.0

    def _clamp_leg_joint(self, index: int) -> None:
        """Keep one leg angle inside the configured hinge limits."""
        if self.ship is None:
            return
        lower = self.scenario.ship.leg_joint_lower_angle
        upper = self.scenario.ship.leg_joint_upper_angle
        angle = float(np.clip(self.ship.leg_angles[index], lower, upper))
        if angle == lower and self.ship.leg_angular_velocities[index] < 0.0:
            self.ship.leg_angular_velocities[index] = 0.0
        if angle == upper and self.ship.leg_angular_velocities[index] > 0.0:
            self.ship.leg_angular_velocities[index] = 0.0
        self.ship.leg_angles[index] = angle

    def _leg_tip_velocity(self, leg_index: int) -> np.ndarray:
        """Return the world-space tip velocity including joint rotation."""
        if self.ship is None:
            return np.zeros(2, dtype=np.float64)
        _, center, axis, _, half_extents = self._leg_geometry(leg_index)
        foot_center = center + axis * half_extents[1]
        ship_to_foot = foot_center - self.ship.position
        rigid_tip_velocity = self.ship.velocity + self.ship.angular_velocity * np.array(
            [-ship_to_foot[1], ship_to_foot[0]],
            dtype=np.float64,
        )
        leg_vector = foot_center - center
        joint_tangent = np.array([-leg_vector[1], leg_vector[0]], dtype=np.float64)
        return rigid_tip_velocity + joint_tangent * self.ship.leg_angular_velocities[leg_index]

    def _leg_impact_speed(self, body: BodyState, leg_index: int) -> float:
        """Compute inward tip speed for one landing leg against a body surface."""
        if self.ship is None:
            return 0.0
        _, center, axis, _, half_extents = self._leg_geometry(leg_index)
        tip = center + axis * half_extents[1]
        tip_velocity = self._leg_tip_velocity(leg_index)
        _, normal = self._leg_circle_penetration(body, leg_index)
        relative = tip_velocity - body.velocity
        return max(0.0, -float(np.dot(relative, normal)))

    def _leg_geometry(
        self,
        leg_index: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return anchor, box center, long axis, side axis, and half-extents for one leg."""
        if self.ship is None:
            raise RuntimeError("Simulation must be reset before requesting geometry.")
        right, up = _basis(self.ship.angle)
        anchor_local = ship_leg_local_anchors(self.scenario.ship.radius)[leg_index]
        anchor_world = self.ship.position + right * anchor_local[0] + up * anchor_local[1]
        side_sign = -1.0 if leg_index == 0 else 1.0
        axis = _unit(side_sign * right * sin(self.ship.leg_angles[leg_index]) - up * cos(self.ship.leg_angles[leg_index]))
        side = np.array([axis[1], -axis[0]], dtype=np.float64)
        half_extents = ship_leg_half_extents(self.scenario.ship.radius)
        center = anchor_world + axis * (ship_leg_top_gap(self.scenario.ship.radius) + half_extents[1])
        return anchor_world, center, axis, side, half_extents

    def _leg_circle_penetration(self, body: BodyState, leg_index: int) -> tuple[float, np.ndarray]:
        """Return penetration depth and normal for one rectangular leg against one body circle."""
        penetration, normal, _ = self._leg_circle_contact(body, leg_index)
        return penetration, normal

    def _leg_circle_contact(self, body: BodyState, leg_index: int) -> tuple[float, np.ndarray, np.ndarray]:
        """Return penetration depth, normal, and closest contact point for one leg/body pair."""
        _, center, axis, side, half_extents = self._leg_geometry(leg_index)
        delta = body.position - center
        local = np.array(
            [np.dot(delta, side), np.dot(delta, axis)],
            dtype=np.float64,
        )
        closest_local = np.clip(local, -half_extents, half_extents)
        closest_world = center + side * closest_local[0] + axis * closest_local[1]
        separation = closest_world - body.position
        distance = _norm(separation)
        if distance <= EPSILON:
            normal = _unit(center - body.position)
        else:
            normal = separation / distance
        return max(0.0, body.config.radius - distance), normal, closest_world

    def _refresh_ship_derivatives(
        self,
        bodies: list[BodyState],
        total_acceleration: np.ndarray,
        total_angular_acceleration: float,
    ) -> None:
        """Refresh derived fields such as local velocity and rotation direction."""
        if self.ship is None:
            return
        right, up = _basis(self.ship.angle)
        self.ship.acceleration = total_acceleration
        self.ship.angular_acceleration = total_angular_acceleration
        self.ship.rotation_direction = float(np.sign(self.ship.angular_velocity))
        self.ship.local_velocity = np.array(
            [np.dot(self.ship.velocity, right), np.dot(self.ship.velocity, up)],
            dtype=np.float64,
        )
        self.ship.local_acceleration = np.array(
            [np.dot(self.ship.acceleration, right), np.dot(self.ship.acceleration, up)],
            dtype=np.float64,
        )
        self.ship.current_mass = self.current_mass()

    def _sample_planet_phases(self) -> None:
        """Freeze the planet angles used for the current episode reset."""
        self._planet_phases = {}
        for body in self.scenario.planets:
            if self.scenario.rules.randomize_planet_phases_on_reset:
                self._planet_phases[body.name] = float(self._rng.uniform(0.0, tau))
            elif body.phase is None:
                self._planet_phases[body.name] = float(self._rng.uniform(0.0, tau))
            else:
                self._planet_phases[body.name] = body.phase

    @staticmethod
    def _find_body_state(body_name: str, bodies: list[BodyState]) -> BodyState:
        """Return a body state by name or raise a descriptive error."""
        for body in bodies:
            if body.name == body_name:
                return body
        raise KeyError(f"Unable to find body {body_name}")
