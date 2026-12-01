# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
"""The 784-64-10 MLP, the same shape nn_core runs today, and small CNNs for
fixfold (Conv3x3 + ReLU + MaxPool2 stages, then dense layers)."""

import torch
from torch import nn

from mnist_mlp.fixed import check_act, leaky_shift


def act_module(act: str) -> nn.Module:
    """The PyTorch module of an activation name (relu, leaky<k>, sigmoid, tanh)."""
    check_act(act)
    if act == "relu":
        return nn.ReLU()
    if act == "sigmoid":
        return nn.Sigmoid()
    if act == "tanh":
        return nn.Tanh()
    return nn.LeakyReLU(2.0 ** -leaky_shift(act))


def init_weight(w: torch.Tensor, act: str) -> None:
    """He for ReLU / LeakyReLU, Xavier for sigmoid / tanh."""
    if act in ("sigmoid", "tanh"):
        nn.init.xavier_normal_(w, gain=nn.init.calculate_gain(act))
    else:
        slope = 0.0 if act == "relu" else 2.0 ** -leaky_shift(act)
        nn.init.kaiming_normal_(w, a=slope, nonlinearity="leaky_relu")


class MLP(nn.Module):
    """Linear layers with the activation `act` on the hidden layers ("relu",
    "leaky<k>" = LeakyReLU with slope 2^-k, the only slopes the core supports,
    or "sigmoid" / "tanh", fixfold's table activations: CORE=stream only);
    the output is linear (logits, no softmax: the hardware takes the argmax)."""

    def __init__(self, sizes: list[int], act: str = "relu"):
        super().__init__()
        layers: list[nn.Module] = []
        for i, (n_in, n_out) in enumerate(zip(sizes, sizes[1:])):
            linear = nn.Linear(n_in, n_out)
            # He initialisation (as NN.Train.initNetwork; Xavier for sigmoid / tanh), zero biases
            init_weight(linear.weight, act)
            nn.init.zeros_(linear.bias)
            layers.append(linear)
            if i < len(sizes) - 2:
                layers.append(act_module(act))
        self.net = nn.Sequential(*layers)
        self.sizes = list(sizes)
        self.act = act

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def linear_layers(self) -> list[nn.Linear]:
        return [m for m in self.net if isinstance(m, nn.Linear)]


class CNN(nn.Module):
    """784 inputs (row-major 28x28, as the MLP and the camera feeder), then per
    entry of `convs` a 3x3 convolution with that many channels (no padding,
    stride 1) + ReLU + 2x2 max pooling, then Flatten (channel-major, as ONNX)
    and dense layers `hidden` + 10 logits. The activation `act` after every
    convolution and hidden dense layer (relu, leaky<k>, sigmoid, tanh)."""

    def __init__(self, convs: list[int], hidden: list[int], act: str = "relu", kernel: int = 3):
        super().__init__()
        layers: list[nn.Module] = [nn.Unflatten(1, (1, 28, 28))]
        c_in, side = 1, 28
        for c in convs:
            conv = nn.Conv2d(c_in, c, kernel)
            init_weight(conv.weight, act)
            nn.init.zeros_(conv.bias)
            layers += [conv, act_module(act), nn.MaxPool2d(2)]
            c_in, side = c, (side - kernel + 1) // 2
            if side < 1:
                raise ValueError(f"CNN: {convs} shrinks 28x28 to nothing")
        layers.append(nn.Flatten())
        dense = [c_in * side * side] + list(hidden) + [10]
        for i, (n_in, n_out) in enumerate(zip(dense, dense[1:])):
            linear = nn.Linear(n_in, n_out)
            init_weight(linear.weight, act)
            nn.init.zeros_(linear.bias)
            layers.append(linear)
            if i < len(dense) - 2:
                layers.append(act_module(act))
        self.net = nn.Sequential(*layers)
        self.convs, self.hidden, self.kernel, self.act = list(convs), list(hidden), kernel, act
        self.sizes = [784] + list(hidden) + [10]  # input, hidden and output sizes (ONNX metadata)
        self.arch = "".join(f"c{c}k{kernel}-{act}-pool2-" for c in convs) + "-".join(map(str, dense))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def save(model, path) -> None:
    if isinstance(model, CNN):
        meta = {"kind": "cnn", "convs": model.convs, "hidden": model.hidden, "kernel": model.kernel}
    else:
        meta = {"sizes": model.sizes}
    torch.save({**meta, "act": model.act, "state_dict": model.state_dict()}, path)


def load(path):
    ckpt = torch.load(path, map_location="cpu")
    if ckpt.get("kind") == "cnn":
        model = CNN(ckpt["convs"], ckpt["hidden"], ckpt.get("act", "relu"), ckpt.get("kernel", 3))
    else:
        model = MLP(ckpt["sizes"], ckpt.get("act", "relu"))
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()
