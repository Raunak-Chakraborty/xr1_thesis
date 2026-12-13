"""Fresh released-base joint runner. The TCP checkpoint loaders stay independent."""
from mibot.models import MIMODEL
from mibot.models.runner.doosan_fresh_runner import DoosanFreshMotionRunner
from mibot.utils.doosan_action_contract import LANGUAGE, RELEASED_BASE, SELECTED, checked_file, validate_action_contract
from mibot.utils.doosan_checkpoint_dispatch import JOINT_SCHEMA, validate_joint_resume
from mibot.utils.doosan_fresh_optimizer import route_last_n
from mibot.utils.doosan_replay import checkpoint_cursor


@MIMODEL.register_module()
class DoosanJointFreshRunner(DoosanFreshMotionRunner):
    def __init__(self, params):
        super().__init__(params)
        self.action_contract = validate_action_contract(params["model"].get("action_contract")).to_dict()
        if (self._resume_step or self._last_n != 1 or not self._pretrained
                or self._compact_cfg["pretrained_sha256"] != RELEASED_BASE
                or self._compact_cfg["language_sha256"] != LANGUAGE
                or self._motion["optimizer_kind"] != "hybrid_muon"):
            raise ValueError("Expected fresh Last-1 released-base hybrid Muon configuration")
        self.joint_identity = None
        self._optimizer_spec = None

    def bind_joint_run(self, identity, optimizer_spec):
        if self.joint_identity is not None or identity["action_contract"] != self.action_contract:
            raise ValueError("Joint run identity mismatch")
        self.joint_identity = dict(identity)
        self._optimizer_spec = optimizer_spec

    def configure_model(self):
        if self.joint_identity is None:
            raise ValueError("Runner requires verified launch or restore provenance")
        if hasattr(self, "model"):
            return
        checked_file(self._pretrained, RELEASED_BASE)
        super().configure_model()
        report = self._motion_meta["initialization"]
        if (report["selected_keys_sha256"] != SELECTED or report["trainable_tensor_count"] != 45
                or report["trainable_parameter_count"] != 141_255_168):
            raise ValueError("Last-1 selected inventory changed")
        digest = self._route_report["sha256"]
        prior = self.joint_identity.get("routing_sha256")
        if prior is not None and prior != digest:
            raise ValueError("Optimizer routing changed")
        self.joint_identity["routing_sha256"] = digest
        groups, _ = route_last_n(self.named_parameters(), last_n=1)
        by_id = {id(p): n for n, p in self.named_parameters() if p.requires_grad}
        self._optimizer_spec = {
            **self._optimizer_spec,
            "parameter_names": {key: [by_id[id(p)] for p in parameters]
                                for key, parameters in groups.items() if parameters},
        }

    def configure_optimizers(self):
        result = super().configure_optimizers()
        by_id = {id(p): n for n, p in self.named_parameters() if p.requires_grad}
        actual = {g["group_name"]: [by_id[id(p)] for p in g["params"]] for g in result["optimizer"].param_groups}
        if actual != self._optimizer_spec["parameter_names"]:
            raise ValueError("Actual optimizer parameter order differs from joint restore inventory")
        return result

    def on_save_checkpoint(self, checkpoint):
        step = int(self.global_step)
        if checkpoint.get("global_step") != step or step < 1:
            raise ValueError("Joint checkpoint step differs from optimizer progress")
        if not checkpoint.get("optimizer_states") or not checkpoint.get("lr_schedulers") or not checkpoint.get("loops"):
            raise ValueError("Joint checkpoint requires full training state")
        checkpoint["xr1_joint_training"] = {
            "schema": JOINT_SCHEMA, "identity": self.joint_identity,
            "selected_inventory": self._motion_meta["initialization"],
            "optimizer_kind": self._motion["optimizer_kind"],
            "resume_bitwise_qualified": False,
        }
        checkpoint["joint_replay_contract"] = self._replay_contract
        checkpoint["joint_replay"] = checkpoint_cursor(self._replay_contract, step)

    def on_load_checkpoint(self, checkpoint):
        validate_joint_resume(checkpoint)
