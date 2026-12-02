"""Track an agent's ordered route stages against committed HA-VLN observations."""

from math import dist, pi, remainder


_STAGE_KINDS = {"approach", "pass", "cross", "turn", "stairs", "stop"}
_TRANSLATION_STAGES = {"pass", "cross", "stairs"}


class HAVLNRouteProgress:
    def __init__(self):
        self.stages = []
        self.index = 0
        self.confirmed = []
        self.anchor = None
        self.stage_start_step = 0
        self.latest_step = 0
        self.last_revision = None
        self.max_displacement = 0.0
        self.max_rotation = 0.0

    @staticmethod
    def _text(value, limit):
        if not isinstance(value, str) or not 1 <= len(value.strip()) <= limit:
            raise ValueError(f"Provide a short non-empty description (up to {limit} characters)")
        return value.strip()

    @classmethod
    def _validated_stages(cls, stages):
        if not stages or len(stages) > 12:
            raise ValueError("Provide 1 to 12 ordered stages")
        result = []
        for stage in stages:
            if set(stage) != {"kind", "condition"} or stage["kind"] not in _STAGE_KINDS:
                raise ValueError("Each stage needs kind and condition")
            result.append({"kind": stage["kind"], "condition": cls._text(stage["condition"], 200)})
        if [i for i, stage in enumerate(result) if stage["kind"] == "stop"] != [len(result) - 1]:
            raise ValueError("The route must end with exactly one stop stage")
        return result

    def _set_anchor(self, observation):
        self.anchor = (tuple(observation["position"]), float(observation["heading"]))
        self.stage_start_step = int(observation["step_count"])
        self.latest_step = self.stage_start_step
        self.max_displacement = 0.0
        self.max_rotation = 0.0

    def start(self, stages, observation):
        if self.stages:
            raise ValueError("A route already exists. Use rewind to revise its active or earlier stages")
        self.stages = self._validated_stages(stages)
        self._set_anchor(observation)

    def observe(self, observation):
        if self.anchor is None or observation["step_count"] <= self.latest_step:
            return
        self.latest_step = int(observation["step_count"])
        position, heading = self.anchor
        self.max_displacement = max(self.max_displacement, dist(position, observation["position"]))
        yaw_change = abs(remainder(float(observation["heading"]) - heading, 2 * pi))
        self.max_rotation = max(self.max_rotation, yaw_change)

    def advance(self, stage_index, evidence, observation):
        if not self.stages:
            raise ValueError("Register a route plan first")
        if type(stage_index) is not int or stage_index != self.index:
            raise ValueError("Confirm only the current route stage")
        stage = self.stages[self.index]["kind"]
        if stage == "stop":
            raise ValueError("The last stage is verified with havln_stop")
        proof = self._text(evidence, 240)
        if stage in _TRANSLATION_STAGES and self.max_displacement < 0.10:
            raise ValueError("This stage needs actual displacement and visual evidence")
        if stage == "turn" and self.max_rotation < pi / 24:
            raise ValueError("This stage needs an observed change in body heading")
        self.confirmed.append({"stage_index": self.index, "step": observation["step_count"], "evidence": proof})
        self.index += 1
        self._set_anchor(observation)

    def rewind(self, stage_index, evidence, observation, stages=None):
        if not self.stages:
            raise ValueError("Register a route plan first")
        if type(stage_index) is not int or not 0 <= stage_index <= self.index:
            raise ValueError("Rewind to a current or previously confirmed stage")
        reason = self._text(evidence, 240)
        if stages is not None:
            replacement = self._validated_stages(stages)
            if stage_index + len(replacement) > 12:
                raise ValueError("The revised route can have at most 12 stages")
            self.stages = self.stages[:stage_index] + replacement
        self.confirmed = self.confirmed[:stage_index]
        self.index = stage_index
        self.last_revision = reason
        self._set_anchor(observation)

    def verify_stop(self, outcome, evidence, observation):
        if not self.stages or observation["max_steps"] - observation["step_count"] <= 1:
            return
        self._text(evidence, 240)
        if outcome == "goal_reached" and self.stages[self.index]["kind"] != "stop":
            raise ValueError("The route still has an active navigation stage. Complete it or explain a blocked stop")

    def summary(self):
        if not self.stages:
            return None
        stage = self.stages[self.index]
        return {
            "active_stage": {"index": self.index, **stage},
            "stage_count": len(self.stages),
            "phase": "verify_goal" if stage["kind"] == "stop" else "navigate",
            "actions_in_stage": self.latest_step - self.stage_start_step,
            "max_displacement_m": round(self.max_displacement, 3),
            "body_turn_observed": self.max_rotation >= pi / 24,
        }

    def report(self):
        return {
            "state": self.summary(),
            "stages": self.stages,
            "confirmed": self.confirmed,
            "last_revision": self.last_revision,
        }
