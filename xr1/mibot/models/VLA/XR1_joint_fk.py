"""Shared training model for both continuation variants."""
from mibot.models import MIMODEL
from mibot.models.VLA.XR1_joint import xr1_joint_expanded
from mibot.utils.joint_fk_loss import AUX, repeat_context


@MIMODEL.register_module()
class xr1_joint_fk_from12k(xr1_joint_expanded):
    def __init__(self, **params):
        super().__init__(**params)
        self.cartesian_objective = None
        self.cartesian_step = 0
        self.cartesian_context = None
        self.calibration_capture = False
        self.calibration_inputs = None

    def forward(self, batch, return_loss=False):
        if not self.training:
            if any(key in batch for key in AUX):
                raise ValueError("Training-side context is forbidden in inference")
            return super().forward(batch, return_loss=return_loss)
        payload = dict(batch)
        q, delta, identity = (payload.pop(key) for key in AUX)
        if (q.shape != (len(payload["action"]), 6) or delta.shape != (len(q), 3, 6)
                or identity.shape != (len(q), 4)):
            raise ValueError("Missing or misaligned training-side context")
        if self.cartesian_context is not None:
            raise RuntimeError("Nested Cartesian training forward")
        if self.cartesian_objective is not None or self.calibration_capture:
            self.cartesian_context = (q, delta)
        try:
            return super().forward(payload, return_loss=return_loss)
        finally:
            self.cartesian_context = None

    def additional_training_loss(self, noisy, timestep, pred, action, mask, prefix, choice, score):
        result = super().additional_training_loss(noisy, timestep, pred, action, mask, prefix, choice, score)
        if self.cartesian_context is not None:
            q, delta = repeat_context(*self.cartesian_context, self.training_repeat)
            if self.calibration_capture:
                self.calibration_inputs = (noisy, timestep, pred, action, mask, q, delta)
            if self.cartesian_objective is not None:
                result.update(self.cartesian_objective(noisy, timestep, pred, mask, q, delta, self.cartesian_step,
                                                       diagnostics=self.endpoint_objective.diagnostic))
        return result
