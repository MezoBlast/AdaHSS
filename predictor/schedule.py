"""Learning-rate clocks and loss changes of each baseline's source schedule over 150 epochs."""

import math


class BaselineSchedule:
    def __init__(self, session, plan):
        self.session, self.optimizer, self.plan = session, session.optimizer, plan
        self.epoch, self.completed = 0, 0
        self.base = [group["lr"] for group in self.optimizer.param_groups]
        self.rates = list(self.base)
        self.hsi_adapter_nodes = [
            math.ceil(plan["total_updates"] * fraction) for fraction in (0.75, 0.9375)
        ]
        self.zoomnext_node = 2 * plan["total_updates"] // 3

    def epoch_start(self, epoch):
        if self.plan["method"] == "birefnet" and epoch >= 131:
            weights = self.session.pix_loss.lambdas_pix_last
            for key, factor in dict(bce=0.0, iou=0.5, mae=0.9, ssim=1.0).items():
                weights[key] *= factor

    def batch_rates(self, images):
        method = self.plan["method"]
        factor = 1.0
        if method == "hsi_adapter":
            factor = 0.1 ** sum(
                self.completed >= node for node in self.hsi_adapter_nodes
            )
        elif method == "zoomnext":
            factor = 0.1 if self.completed >= self.zoomnext_node else 1.0
        elif method == "poolnet":
            factor = 0.1 if self.epoch >= 100 else 1.0
        self.rates = [base * factor for base in self.base]
        if method in ("sam3_unet", "dssn", "dstc"):
            floors = [base * 0.1 if method == "dstc" else 1e-7 for base in self.base]
            self.rates = [
                floor + (base - floor) * (1 + math.cos(math.pi * self.epoch / 150)) / 2
                for base, floor in zip(self.base, floors)
            ]
        rates = [rate * images / self.plan["images_per_update"] for rate in self.rates]
        for group, rate in zip(self.optimizer.param_groups, rates):
            group["lr"] = rate
        return rates

    def epoch_end(self):
        self.epoch += 1
        if self.plan["method"] == "poolnet" and self.epoch == 100:
            self.optimizer.state.clear()
        self.batch_rates(self.plan["images_per_update"])

    def state_dict(self):
        state = dict(
            epoch=self.epoch, completed=self.completed, base=self.base, rates=self.rates
        )
        if self.plan["method"] == "birefnet":
            state["pixel_weights"] = dict(self.session.pix_loss.lambdas_pix_last)
        return state

    def load_state_dict(self, state):
        self.epoch, self.completed, self.base = (
            state["epoch"],
            state["completed"],
            state["base"],
        )
        if "pixel_weights" in state:
            self.session.pix_loss.lambdas_pix_last.update(state["pixel_weights"])
        self.batch_rates(self.plan["images_per_update"])
