"""Red-light-runner vehicle behaviour, expressed on the behaviour framework."""

from __future__ import annotations

from CarlaBEV.src.actors.behavior.framework import (
    Always,
    AtTimeS,
    Behavior,
    SetTargetSpeed,
    SetInitialSpeed,
    State,
    Trigger,
)


class RedLightRunnerBehavior(Behavior):
    """Hold upstream, then launch across a red-controlled junction.

    When ``launch_trigger`` is provided (reactive mode), the adversary waits at
    rest until the trigger fires and then enters ``running`` at its cruise
    speed. When ``launch_trigger`` is ``None`` and ``start_delay > 0``, it
    waits at rest until ``AtTimeS(start_delay)``. When ``start_delay <= 0`` and
    no trigger is given, it rolls immediately from spawn speed (preserving
    legacy constant-speed start while keeping the actor scripted).
    """

    def __init__(
        self,
        start_delay: float = 0.0,
        *,
        launch_trigger: Trigger | None = None,
    ):
        self.start_delay = float(start_delay)
        self.launch_trigger = launch_trigger

        immediate = launch_trigger is None and self.start_delay <= 0.0
        if launch_trigger is not None:
            trigger: Trigger = launch_trigger
        elif self.start_delay > 0.0:
            trigger = AtTimeS(self.start_delay)
        else:
            trigger = Always()

        if immediate:
            waiting = State(
                "waiting",
                transitions=((trigger, "running"),),
            )
            running = State("running")
        else:
            waiting = State(
                "waiting",
                speed_mps=0.0,
                on_enter=(SetInitialSpeed(0.0),),
                transitions=((trigger, "running"),),
            )
            running = State(
                "running",
                on_enter=(SetTargetSpeed(None),),
            )

        super().__init__(
            {"waiting": waiting, "running": running},
            initial="waiting",
            name="red_light_runner",
        )

    @property
    def running(self) -> bool:
        return self.state_name == "running"
