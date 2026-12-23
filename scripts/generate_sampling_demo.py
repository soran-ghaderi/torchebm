r"""Train the landing page models and export their CUDA sampling runs.

Run `python -m scripts.generate_sampling_demo` on an idle CUDA device.
Use `--pack-only` to rebuild the showcase and reference data without training.
Each gzip recording stores a JSON header and frame-major int16 coordinate
deltas. Only the initial noise batch is shared. The separate reference file
stores absolute coordinates.
"""

import argparse
import gzip
import json
import statistics
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import torch

from torchebm.couplings import SinkhornCoupling
from torchebm.datasets import (
    CheckerboardDataset,
    EightGaussiansDataset,
    PinwheelDataset,
)
from torchebm.interpolants import LinearInterpolant
from torchebm.losses import (
    DriftingLoss,
    EquilibriumMatchingLoss,
    FlowMatchingLoss,
    MeanFlowLoss,
    MixedFieldMatchingLoss,
)
from torchebm.models import MLP
from torchebm.samplers import FlowMapSampler, MixedFieldSampler, ODESampler
from torchebm.utils import average_velocity_jvp, sample_time_pairs

ASSETS = Path(__file__).resolve().parents[1] / "docs/assets"
MFM_SETTINGS = {
    "pinwheel": (13, 4, 1.08),
    "checkerboard": (8, 4, 1.53),
    "gaussians": (5, 3, 0.95),
    "logo": (10, 3, 1.8),
}
TARGETS = tuple(MFM_SETTINGS)
METHODS = ("flow", "mixed", "meanflow", "drifting")
SHOWCASE = dict(
    flow="pinwheel", mixed="checkerboard", meanflow="logo", drifting="gaussians"
)
DIRECTORY = ASSETS / "generation"
BATCH = 1024
SAMPLES = 2048
SCALE = 4096
WORDMARK = "TorchEBM"
LOGO_GROUPS = (2, 2, 2, 1, 1, 1, 1, 1, 1, 2, 2)


def logo_points(n, device="cuda"):
    r"""Sample the three Penrose faces and eight letters in local coordinates.

    Each class gets one or two groups of particles, with more points for
    the faces and the wide B and M. The final layout uses uniform scaling
    per class to preserve the aspect ratio of the source geometry.
    """
    from matplotlib.font_manager import FontProperties, findfont
    from PIL import ImageFont

    svg = ElementTree.parse(ASSETS / "images/penrose_nabla.svg")
    xy = torch.rand(n * 6, 2, device=device) * 500
    x, y = xy.unbind(1)
    parts, centers, scales = [], [], []
    group_size = n // sum(LOGO_GROUPS)
    for polygon in svg.findall("{*}polygon"):
        vertices = torch.tensor(
            [
                [float(v) for v in pair.split(",")]
                for pair in polygon.get("points").split()
            ],
            device=device,
        )
        x1, y1 = vertices.unbind(1)
        x2, y2 = vertices.roll(1, 0).unbind(1)
        crossing = (y[:, None] > y1) != (y[:, None] > y2)
        side = (x[:, None] - x1) * (y2 - y1) < (y[:, None] - y1) * (x2 - x1)
        inside = (crossing & (side == (y2 > y1))).sum(1).remainder(2).bool()
        face = xy[inside][: group_size * LOGO_GROUPS[len(parts)]]
        parts.append(
            (face - xy.new_tensor([250, 235])) * xy.new_tensor([0.011, -0.011])
        )
        centers.append([0, 0.55])
        scales.append(0.8)

    font = ImageFont.truetype(findfont(FontProperties(weight="bold")), size=256)
    gap = 14
    width = sum(font.getlength(letter) for letter in WORDMARK) + gap * (
        len(WORDMARK) - 1
    )
    scale = 4.42 / width
    cursor = -width / 2
    for letter in WORDMARK:
        mask = font.getmask(letter, mode="L")
        weights = torch.frombuffer(bytearray(bytes(mask)), dtype=torch.uint8).to(
            device, torch.float32
        )
        pixel = torch.multinomial(
            weights, group_size * LOGO_GROUPS[len(parts)], replacement=True
        )
        left, top, _, _ = font.getbbox(letter, anchor="ls")
        w, h = mask.size
        x = pixel % w - w / 2
        y = h / 2 - pixel // w
        parts.append(torch.stack((x, y), 1) * (3.8 / h))
        centers.append([(cursor + left + w / 2) * scale, (-top - h / 2) * scale - 1.91])
        scales.append(h / 3.8 * scale)
        cursor += font.getlength(letter) + gap
    return torch.cat(parts), xy.new_tensor(centers), xy.new_tensor(scales)[:, None]


def logo_labels(n, device="cuda"):
    r"""Class labels in SVG draw order followed by wordmark order."""
    groups = [i for i, count in enumerate(LOGO_GROUPS) for _ in range(count)]
    return torch.tensor(groups, device=device).repeat_interleave(n // len(groups))


def target(name, n=65536, device="cuda"):
    options = dict(n_samples=n, device=device)
    if name == "pinwheel":
        return PinwheelDataset(**options)
    if name == "checkerboard":
        return CheckerboardDataset(range_limit=2, parity="even", **options)
    if name == "gaussians":
        return EightGaussiansDataset(std=0.12, **options)
    raise ValueError(name)


def build_model(method, conditional):
    plain = method == "drifting" and not conditional
    with torch.device("cuda"):
        return MLP(
            in_dim=2,
            hidden_dim=256,
            depth=4,
            conditioning=None if plain else "concat",
            cond_dim=None if plain else 32,
            num_classes=len(LOGO_GROUPS) if conditional else None,
            time_invariant=method == "eqm",
            max_time=0.9 if method == "mixed" else None,
            prediction_type="average_velocity" if method == "meanflow" else "velocity",
        )


def train(method, points, labels=None, *, endpoint_penalty="in_batch"):
    torch.manual_seed(42)
    path = LinearInterpolant()
    if method == "meanflow":
        coupling = SinkhornCoupling(reg=0.04, n_iters=50)
        if not isinstance(points, torch.Tensor):
            points = points.get_data()
        points = torch.cat(
            [
                torch.stack(tuple(coupling(torch.randn_like(batch), batch)), 1)
                for batch in points.split(BATCH)
            ]
        )
    objective = {
        "flow": FlowMatchingLoss(),
        "eqm": EquilibriumMatchingLoss(ct_threshold=0.9),
        "mixed": MixedFieldMatchingLoss(
            ct_threshold=0.9, endpoint_penalty=endpoint_penalty, n_clean=32
        ),
        "meanflow": MeanFlowLoss(),
        "drifting": DriftingLoss(),
    }[method]
    model = build_model(method, labels is not None)
    separate = method == "mixed" and endpoint_penalty == "separate"
    if separate:
        clean_time = torch.full((BATCH,), model.max_time, device="cuda")
    lr = torch.tensor(0.001, device="cuda")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, capturable=True, fused=True)

    def update():
        optimizer.zero_grad(set_to_none=True)
        y = None
        if isinstance(points, torch.Tensor):
            if labels is not None and method == "drifting":
                size = len(points) // sum(LOGO_GROUPS)
                indices = torch.randint(size, (BATCH,), device="cuda")
                indices += (
                    torch.arange(BATCH, device="cuda")
                    // (BATCH // sum(LOGO_GROUPS))
                    * size
                )
            else:
                indices = torch.randint(len(points), (BATCH,), device="cuda")
            data = points.index_select(0, indices)
            if labels is not None:
                y = labels.index_select(0, indices)
        else:
            data = points.get_batch(BATCH)
        if method == "meanflow":
            x0, x1 = data.unbind(1)
        else:
            x0, x1 = torch.randn_like(data), data
        if method == "drifting":
            loss = objective((x0 + model(x0, y=y)).view(-1, 64, 2), x1.view(-1, 64, 2))
        elif method == "meanflow":
            s, t = sample_time_pairs(BATCH, weighting_scheme="uniform", device="cuda")
            x, v = path(x0, x1, s)
            u, du = average_velocity_jvp(model, x, s, t, v, y)
            loss = objective(u, du, v, s, t)
        else:
            t = (
                objective.sample_times(BATCH, device="cuda")
                if method == "mixed"
                else torch.rand(BATCH, device="cuda")
            )
            x, v = path(x0, x1, t)
            field = model(x, t, y)
            if separate:
                loss = objective(field, v, t, clean=model(x1, clean_time, y))
            elif method == "flow":
                loss = objective(field, v)
            else:
                loss = objective(field, v, t)
        loss.backward()
        optimizer.step()

    for _ in range(5):
        update()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        update()
    for rate, steps in [(0.001, 8000), (0.0003, 3000), (0.00005, 1000)]:
        lr.fill_(rate)
        for _ in range(steps):
            graph.replay()
    return model.eval()


def latency(generate):
    r"""Median device time in ms per batch, excluding noise and trajectory recording."""
    for _ in range(5):
        generate()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = generate()
    for _ in range(20):
        graph.replay()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(52)]
    events[0].record()
    for event in events[1:]:
        for _ in range(10):
            graph.replay()
        event.record()
    torch.cuda.synchronize()
    torch.testing.assert_close(result, generate())
    return statistics.median(a.elapsed_time(b) / 10 for a, b in zip(events, events[1:]))


@torch.no_grad()
def sample(method, model, noise, name, layout=None):
    if method == "flow":
        sampler = ODESampler(integrator="euler")
        options = dict(n_steps=32)
    elif method == "mixed":
        transport, refinement, rate = MFM_SETTINGS[name]
        sampler = MixedFieldSampler(
            ct_threshold=0.9, integrator="euler", refinement_rate=rate
        )
        options = dict(n_steps=transport, n_refinement_steps=refinement)
    elif method == "meanflow":
        sampler = FlowMapSampler(prediction_type="average_velocity")
        options = dict(n_steps=1)

    labels = None
    if layout is not None:
        labels = logo_labels(len(noise))
        centers, scales = (v.index_select(0, labels) for v in layout)

    def generate(record=False):
        if method == "drifting":
            out = noise + model(noise, y=labels)
            if record:
                out = out[:, None]
        else:
            out = sampler(
                model,
                noise,
                **options,
                model_kwargs={"y": labels} if labels is not None else None,
                return_trajectory=record,
            )
        if layout is None:
            return out
        if not record:
            return out * scales + centers
        t = torch.linspace(0, 1, out.size(1) + 1, device="cuda")[1:, None]
        return out.lerp(out * scales[:, None] + centers[:, None], t)

    calls = []
    hook = model.register_forward_hook(lambda *_: calls.append(1))
    frames = generate(True).transpose(0, 1)
    hook.remove()
    assert len(calls) == len(frames) and torch.isfinite(frames).all()
    if frames[-1].std(dim=0).min() < 0.3:
        raise ValueError(f"{method} collapsed during training")
    torch.testing.assert_close(frames[-1], generate())
    ms = latency(generate)
    print(f"  {method}: {len(calls)} calls, {ms:.4f} ms", flush=True)
    metrics = dict(calls=len(calls), ms=round(ms, 6))
    if method == "mixed":
        metrics.update(refinementSteps=refinement, refinementRate=rate)
    return frames, metrics


def showcase():
    r"""Pack one trajectory per method and a static preview from existing recordings."""
    from PIL import Image, ImageDraw

    width = 480
    image = Image.new("RGB", (width * 4, width), "#101011")
    plot = ImageDraw.Draw(image, "RGBA")
    colors = ("#ff3ea5", "#00e5ff", "#c7ff00", "#ff6f61")
    header = dict(count=SAMPLES, scale=SCALE, methods={})
    frames = []
    for i, (method, name) in enumerate(SHOWCASE.items()):
        raw = gzip.decompress((DIRECTORY / f"{name}.bin").read_bytes())
        meta, payload = raw.split(b"\n", 1)
        meta = json.loads(meta)
        assert meta["count"] == SAMPLES and meta["scale"] == SCALE
        states = np.frombuffer(payload, dtype="<i2").reshape(-1, SAMPLES, 2)
        states = states.cumsum(axis=0, dtype="<i2")
        if not frames:
            frames.append(states[:1])
            header["gpu"] = meta["gpu"]
        np.testing.assert_array_equal(states[0], frames[0][0])
        assert header["gpu"] == meta["gpu"]
        start = 1
        for key, settings in meta["methods"].items():
            if key == method:
                break
            start += settings["calls"]
        settings = meta["methods"][method]
        frames.append(states[start : start + settings["calls"]])
        header["methods"][method] = dict(settings, target=name)
        face = meta.get("faceSize")
        if face:
            header["faceSize"] = face
        unit = width / (5.1 * SCALE)
        for index, (x, y) in enumerate(frames[-1][-1]):
            part = min(index // face, 3) if face else 3
            alpha = ("a3", "ff", "59", "de")[part]
            plot.circle(
                ((i + 0.5) * width + unit * x, width / 2 - unit * y),
                2,
                colors[i] + alpha,
            )
    image.save(DIRECTORY / "showcase.webp", lossless=True)
    coords = np.concatenate(frames)
    deltas = np.diff(coords, axis=0, prepend=np.zeros_like(coords[:1]))
    payload = json.dumps(header).encode() + b"\n" + deltas.astype("<i2").tobytes()
    (DIRECTORY / "showcase.bin").write_bytes(gzip.compress(payload, mtime=0))


def reference_points(device):
    r"""Draw independent dataset samples for the target view without running models."""
    torch.manual_seed(71)
    points, centers, scales = logo_points(SAMPLES, device)
    labels = logo_labels(SAMPLES, device)
    logo = points * scales[labels] + centers[labels]
    references = {
        name: logo if name == "logo" else target(name, SAMPLES, device).get_data()
        for name in TARGETS
    }
    xy = (torch.stack(list(references.values())) * SCALE).round().short()
    payload = (
        json.dumps(TARGETS).encode() + b"\n" + xy.cpu().numpy().astype("<i2").tobytes()
    )
    (DIRECTORY / "targets.bin").write_bytes(gzip.compress(payload, mtime=0))


def training_data(name):
    torch.manual_seed(7)
    noise = torch.randn(SAMPLES, 2, device="cuda")
    labels = layout = None
    if name == "logo":
        points, *layout = logo_points(65536)
        labels = logo_labels(len(points))
    else:
        points = target(name)
    return noise, points, labels, layout


def export(name):
    noise, points, labels, layout = training_data(name)
    batches = [noise[None]]
    header = dict(
        gpu=torch.cuda.get_device_name(), count=SAMPLES, scale=SCALE, methods={}
    )
    if name == "logo":
        header["faceSize"] = SAMPLES * LOGO_GROUPS[0] // sum(LOGO_GROUPS)
    print(name, flush=True)
    for method in METHODS:
        frames, metrics = sample(
            method, train(method, points, labels), noise, name, layout
        )
        batches.append(frames)
        header["methods"][method] = metrics
    coords = (torch.cat(batches) * SCALE).round()
    assert coords.abs().max() < 32768
    coords = coords.short()
    encoded = torch.diff(coords, dim=0, prepend=torch.zeros_like(coords[:1]))
    payload = (
        json.dumps(header).encode()
        + b"\n"
        + encoded.cpu().numpy().astype("<i2").tobytes()
    )
    DIRECTORY.mkdir(exist_ok=True)
    (DIRECTORY / f"{name}.bin").write_bytes(gzip.compress(payload, mtime=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("targets", nargs="*", help="Subset of " + ", ".join(TARGETS))
    parser.add_argument(
        "--pack-only",
        action="store_true",
        help="Build web assets from existing recordings",
    )
    args = parser.parse_args()
    if not args.pack_only:
        with torch.cuda.stream(torch.cuda.Stream()):
            for name in args.targets or TARGETS:
                if name not in TARGETS:
                    parser.error(f"Unknown target {name}")
                export(name)
    if all((DIRECTORY / f"{name}.bin").exists() for name in TARGETS):
        showcase()
        reference_points("cuda" if torch.cuda.is_available() else "cpu")
    elif args.pack_only:
        parser.error("All four dataset recordings are required to pack the showcase")
