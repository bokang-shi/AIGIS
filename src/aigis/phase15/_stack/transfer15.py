"""Replay the fitted ensemble on sequential public query blocks. This module reads no test labels."""

from . import switch15 as switch
from .prospect15 import Message
import torch


class Mixer(Message):
    def __init__(self, arms, graph):
        self.edges = graph
        self.mods = {}
        for arm in arms:
            mods = []
            for j in range(4):
                a = torch.load(
                    switch.SW / arm / f"fold{j}.pt",
                    map_location="cpu",
                    weights_only=True,
                )
                net = switch.Switcher(
                    a["names"], a["state"]["mu"], a["state"]["sd"], a["cfg"]
                )
                net.load_state_dict(a["state"])
                mods.append(net.cuda().eval())
            self.mods[arm] = mods
