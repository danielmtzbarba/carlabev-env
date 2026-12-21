"""Timed or ego-triggered braking lead vehicle, expressed on the behaviour framework."""

from __future__ import annotations

from CarlaBEV.src.actors.behavior.framework import (
    AtTimeS,
    Behavior,
    RampSpeed,
    State,
    Trigger,
)


class LeadBrakeBehavior(Behavior):
    """Cruise, then ramp the target speed down at ``dec_rate`` [m/s^2].

    When ``brake_trigger`` is ``None`` (default), braking starts at the first
    step whose end-of-step time reaches ``start_brake_t``; otherwise the custom
    :class:`Trigger` governs the ``cruise -> braking`` transition. The ramp is
    applied on entry and every step after, and the rate is fed forward to the
    speed loop by the actor.
    """

    def __init__(
        self,
        start_brake_t=3.5,
        dec_rate=1.0,
        *,
        brake_trigger: Trigger | None = None,
    ):
        self.start_brake_t = float(start_brake_t)
        self.dec_rate = float(dec_rate)
        self.brake_trigger = brake_trigger
        ramp = RampSpeed(-self.dec_rate)
        trigger = (
            brake_trigger if brake_trigger is not None else AtTimeS(self.start_brake_t)
        )
        super().__init__(
            {
                "cruise": State("cruise", transitions=((trigger, "braking"),)),
                "braking": State("braking", on_enter=(ramp,), each_step=(ramp,)),
            },
            initial="cruise",
            name="timed_brake",
        )

    @property
    def braking(self) -> bool:
        return self.state_name == "braking"
