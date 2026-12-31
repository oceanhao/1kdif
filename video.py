"""Generate 32×32 video with four hand-authored actions per CIFAR-10 class.

    python video.py --label 3 --action 1 --seed 42 --out tail.gif
    python video.py --out video.bin
    python video.py --file video.bin --label 7 --action 4 --out horse.npy

Each class uses one pose. Actions 1–4 are listed by class in video_weights().
The 1,024-byte checkpoint contains the 768-byte Y34 image model, 40 six-byte
actions and 16 bytes of settings. Loading it uses NumPy and the sampler in
training/web/neural.py. Only GIF export requires Pillow.
"""
import argparse
import base64
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np


# Keys are in checkpoint order. Values select fixed poses in the image sampler.
VIEWS = {"side": -1, "front": 1, "alt": 2}
CHECKPOINT = np.dtype([
    ("image", "u1", 768),
    ("actions", "u1", (10, 4, 2, 3)),  # class, action, motion term, bytes
    ("views", "u1", 10),               # one view per class
    ("cycles", "u1", 4),               # oscillations per loop
    ("loop_seconds", "u1"),
    ("scale", "u1"),
])
assert CHECKPOINT.itemsize == 1024

# A term is (vertices, waveform, cycles per loop, dx, dy).
# For TURN the last two fields are steps of 3 degrees and 5% zoom.
SWING, PULSE, TAP, TURN = range(4)


def video_weights():
    """Pack the image weights and motion parameters into a 1,024-byte checkpoint."""
    from diffusion import WEIGHTS

    data = np.zeros(1, dtype=CHECKPOINT)[0]
    data["image"] = np.frombuffer(base64.urlsafe_b64decode(WEIGHTS), np.uint8)
    data["loop_seconds"], data["scale"] = 2, 1
    cycles = (1, 2, 3, 4)
    data["cycles"] = cycles
    views = ("side", "side", "front", "side", "side",
             "front", "side", "alt", "alt", "side")
    data["views"] = [tuple(VIEWS).index(v) for v in views]

    def put(label, action, first, second):
        n = 10 if views[label] == "front" else 12
        rows = data["actions"][label, action - 1]
        for row, (ids, kind, count, dx, dy) in zip(rows, (first, second)):
            mask = sum(1 << i for i in (range(n) if ids is None else set(ids)))
            if not (0 < mask < 1 << n and -8 <= dx <= 7 and -8 <= dy <= 7):
                raise ValueError("Bad motion mask or amplitude")
            # Low 12 bits: point mask. High 4 bits: 2 for time, 2 for waveform.
            code = mask | (cycles.index(count) << 12) | (kind << 14)
            row[:] = (code & 255, code >> 8, ((dx & 15) << 4) | (dy & 15))

    all_pts = None
    # Airplane, side. The nose points right before the seed-dependent flip.
    put(0, 1, (all_pts, PULSE, 1, -1, -5), (all_pts, TURN, 1, -3, 0))  # Climb
    put(0, 2, (all_pts, TAP, 1, 0, 4), (all_pts, TURN, 2, 3, 0))  # Dive
    put(0, 3, ((4, 5), PULSE, 1, 6, 7), ((10,), PULSE, 1, 5, -6))  # Bank
    put(0, 4, (all_pts, TURN, 1, 0, 4), (all_pts, SWING, 1, 1, 1))  # Approach and recede

    # Automobile, side. Wheel centers are points 10 and 11.
    put(1, 1, (all_pts, PULSE, 1, 5, 0), ((1, 2, 6, 7, 8, 9), SWING, 1, -2, 0))  # Pull away
    put(1, 2, ((2, 3, 4, 8, 9), TAP, 2, 0, 2), ((0, 1, 5, 6, 7), TAP, 2, 0, -2))  # Brake
    put(1, 3, ((2, 3, 4, 8, 9, 11), TAP, 2, 0, -4), ((0, 1, 5, 6, 7, 10), PULSE, 2, 0, -4))  # Drive over a bump
    put(1, 4, ((1, 2, 7, 8), PULSE, 1, -2, 5), ((6, 9), PULSE, 1, -2, 1))  # Lower the roof

    # Bird, front. Points 2 and 3 are mirrored to form both wingtips.
    put(2, 1, ((2, 3), SWING, 4, 1, -6), ((0, 1, 5, 6, 7, 8, 9), SWING, 4, 0, 1))  # Flap wings
    put(2, 2, ((2, 3), PULSE, 1, 7, 7), ((1, 4), PULSE, 1, 2, 3))  # Fold wings
    put(2, 3, (all_pts, SWING, 1, 0, 3), ((2, 3), PULSE, 1, 0, 4))  # Glide
    put(2, 4, (all_pts, PULSE, 1, 0, 6), ((2, 3, 4), SWING, 1, 2, -4))  # Swoop

    # Cat, side. Tail tip 10, ears 3 and 5, eye 11.
    put(3, 1, ((10,), SWING, 2, 5, 0), ((10,), PULSE, 4, 0, 2))  # Swing tail
    put(3, 2, ((2, 3, 4, 5, 6, 7, 11), PULSE, 2, 0, 3), ((4, 5, 6, 11), PULSE, 2, 0, 2))  # Nod
    put(3, 3, ((3,), TAP, 3, -3, 4), ((5,), PULSE, 3, 2, 3))  # Twitch ears
    put(3, 4, ((1, 2, 3, 4, 5, 6, 7, 11), PULSE, 1, 2, 7), ((10,), PULSE, 1, -4, 3))  # Crouch

    # Deer, side. Points 8 and 10 are rear and front hooves.
    put(4, 1, ((2, 3, 4, 11), PULSE, 1, 0, 7), ((3, 4), PULSE, 1, 0, 5))  # Lower head
    put(4, 2, ((10,), PULSE, 2, -5, -6), ((5, 9), PULSE, 2, -1, -1))  # Lift a hoof
    put(4, 3, ((8,), SWING, 2, 4, -1), ((10,), SWING, 2, -4, 1))  # Walk
    put(4, 4, (all_pts, PULSE, 1, 0, -5), ((8, 10), SWING, 1, -4, -1))  # Hop

    # Dog, front. Ear tips, lower muzzle, and face outline.
    put(5, 1, ((6,), PULSE, 2, -4, -6), ((0, 5), TAP, 2, -2, -1))  # Flap ears
    put(5, 2, ((8, 9), PULSE, 3, 0, 4), ((2, 3), TAP, 3, 0, 2))  # Sniff
    put(5, 3, (all_pts, TURN, 1, 0, 4), ((8, 9), SWING, 2, 0, 1))  # Lean closer
    put(5, 4, (all_pts, PULSE, 1, 0, 5), ((5, 6), SWING, 2, -2, 1))  # Peek

    # Frog, side. The eye is a separate point, 8.
    put(6, 1, ((5, 6), PULSE, 2, 2, 5), ((7, 9, 10), PULSE, 2, -1, 2))  # Puff cheeks
    put(6, 2, ((1, 2, 3, 4, 8, 9, 11), PULSE, 1, 0, 6), ((0, 1, 7), PULSE, 1, -3, 0))  # Squat
    put(6, 3, (all_pts, PULSE, 2, 0, -5), ((0, 7, 10), TAP, 2, -3, 3))  # Hop twice
    put(6, 4, (all_pts, SWING, 1, 4, 0), (all_pts, PULSE, 2, 0, -6))  # Jump back and forth

    # Horse, alternate pose. Points 9 and 11 are the hooves.
    put(7, 1, ((9,), PULSE, 2, 7, 4), ((11,), PULSE, 2, -7, -2))  # Trot
    put(7, 2, (all_pts, TURN, 1, -3, 0), ((11,), TAP, 1, 2, -6))  # Rear up
    put(7, 3, ((2, 3, 4, 5), SWING, 2, 2, 2), ((3, 4), PULSE, 2, 0, 4))  # Toss head
    put(7, 4, (all_pts, PULSE, 1, 0, -4), ((9, 11), PULSE, 1, -2, -4))  # Leap

    # Ship, alternate pose. Hull 0..3, mast 4..5, sails 6..11.
    put(8, 1, (all_pts, TURN, 1, 3, 0), (all_pts, PULSE, 2, 0, 1))  # Roll
    put(8, 2, (all_pts, SWING, 2, 0, 2), (all_pts, SWING, 1, 1, 0))  # Bob
    put(8, 3, ((6, 9), SWING, 2, 3, 0), ((8, 10), PULSE, 2, 3, -2))  # Billow sails
    put(8, 4, (all_pts, TURN, 1, 0, -3), (all_pts, SWING, 1, 3, -1))  # Sail away

    # Truck, side. Box 0..3, cab 4..8, wheels 9..10, window 11.
    put(9, 1, ((0, 1), PULSE, 1, -3, 0), ((1, 2), PULSE, 1, -1, -6))  # Tip bed
    put(9, 2, ((0, 1, 2, 3), SWING, 3, 0, 2), ((4, 5, 6, 7, 8, 11), PULSE, 3, 0, -2))  # Bounce
    put(9, 3, (all_pts, PULSE, 1, 3, 0), ((5, 6, 7, 11), TAP, 1, 1, 3))  # Brake
    put(9, 4, (all_pts, PULSE, 1, -5, 0), ((0, 1, 4, 5), SWING, 1, 1, 0))  # Reverse
    return data.tobytes()


def motion(data, label, action, rest, times, strength=1., phase=0.):
    """Return [time, point, xy] offsets for the active contour only."""
    offsets = np.zeros((len(times), len(rest), 2))
    omega = 2 * np.pi / int(data["loop_seconds"])
    for lo, hi, amp in data["actions"][label, action - 1].astype(int):
        code = int(lo + 256 * hi)
        selected = ((code >> np.arange(len(rest))) & 1).astype(bool)
        kind = code >> 14
        count = int(data["cycles"][(code >> 12) & 3])
        x, y = ((np.array([amp >> 4, amp & 15]) + 8) % 16 - 8) / data["scale"]
        theta = omega * count * times + phase
        sine = np.sin(theta)
        if kind == TURN:
            # Apply the scale and rotation to the rest shape, about image center.
            t = strength * sine
            angle = np.deg2rad(3 * x) * t
            c, s = np.cos(angle), np.sin(angle)
            matrix = np.stack((c, -s, s, c), axis=1).reshape(-1, 2, 2)
            xy = rest[selected] - 15.5
            moved = np.einsum("tij,nj->tni", matrix, xy)
            offsets[:, selected] += moved * (1 + .05 * y * t[:, None, None]) - xy
        else:
            wave = (sine, .5 - .5 * np.cos(theta), np.maximum(0, sine)**2)[kind]
            offsets[:, selected] += strength * wave[:, None, None] * np.array([x, y])
    return offsets


def _sampler(image):
    """Load an isolated copy of the NumPy sampler for this clip."""
    path = Path(__file__).resolve().parent / "training/web/neural.py"
    spec = spec_from_file_location("_clip_sampler", path)
    sampler = module_from_spec(spec)
    spec.loader.exec_module(sampler)
    sampler.WEIGHTS = base64.urlsafe_b64encode(image).decode("ascii")
    if not sampler.WEIGHTS.startswith("Y34"):
        raise ValueError("Expected Y34 image weights")
    return sampler


def _pose(bits, view):
    symbols, width = {
        "side": (slice(0, 120), 10),
        "front": (slice(120, 210), 9),
        "alt": (slice(210, 330), 10),
    }[view]
    points = bits[symbols].reshape(-1, width)
    tags = points[:, :2] @ [2, 1]
    if not tags[0]:
        raise ValueError("Missing contour start")
    x = points[:, 2:-4] @ (1 << np.arange(width - 7, -1, -1))
    y = points[:, -4:] @ [8, 4, 2, 1]
    rest = np.column_stack((x * (15/7 if width == 9 else 2), 2*y)) + .5
    return tags, rest


def _masks(tags, rest, offsets):
    """Rasterize the chosen pose before front-view mirroring."""
    # Same segment distance and fill rule as 1kdif, with floating-point vertices.
    starts = np.flatnonzero(tags)
    ends = np.r_[starts[1:], len(tags)] - 1
    nxt = np.arange(1, len(tags) + 1)
    nxt[ends] = starts
    radius = np.choose((ends - starts).clip(0, 2), [1.52, .94, .24])[:, None, None]
    yy, xx = np.indices((32, 32))
    for delta in offsets:
        x, y = (rest + delta).T[:, :, None, None]
        u, v = x[nxt] - x, y[nxt] - y
        dx, dy = xx - x, yy - y
        t = ((u*dx + v*dy) / (u*u + v*v + 1e-12)).clip(0, 1)
        dist = np.minimum.reduceat(np.hypot(dx - u*t, dy - v*t), starts)
        cross = ((dy >= 0) != (dy >= v)) & (dx < dy*u / (v + 1e-12))
        inside = np.logical_xor.reduceat(cross, starts)
        fill = (.5 + radius + np.where(inside, dist, -dist)).clip(0, 1)
        yield np.dstack([fill[tags[starts] == k].max(0, initial=0) for k in (1, 2, 3)])


def generate_video(label=2, action=1, seed=42, fps=24, frames=48,
                   strength=1., phase=0., file=None):
    """Sample a T × 32 × 32 × 3 RGB clip from a class, a 1-based action and a seed."""
    if label not in range(10) or action not in range(1, 5) or fps <= 0 or frames < 1:
        raise ValueError("Invalid class, action, fps or frame count")
    raw = video_weights() if file is None else Path(file).read_bytes()
    if len(raw) != CHECKPOINT.itemsize:
        raise ValueError("Expected a 1,024-byte video checkpoint")
    data = np.frombuffer(raw, CHECKPOINT)[0]
    if not data["loop_seconds"] or not data["scale"] or not data["cycles"].all():
        raise ValueError("Invalid motion timing or scale")
    if np.any(data["views"] >= len(VIEWS)):
        raise ValueError("Invalid pose in video checkpoint")
    view = tuple(VIEWS)[data["views"][label]]
    sampler = _sampler(data["image"])
    bits, _, _ = sampler.unpack(label)
    tags, rest = _pose(bits, view)
    offsets = motion(data, label, action, rest, np.arange(frames) / fps, strength, phase)

    def render(mask):
        sampler.contours = lambda *_: mask
        return sampler.generate(label, seed, view=VIEWS[view])

    return np.stack([render(mask) for mask in _masks(tags, rest, offsets)])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--label", type=int, default=2, choices=range(10))
    p.add_argument("--action", type=int, default=1, choices=range(1, 5))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--phase", type=float, default=0.)
    p.add_argument("--strength", type=float, default=1.)
    p.add_argument("--frames", type=int, default=48)
    p.add_argument("--fps", type=float, default=24)
    p.add_argument("--file", type=Path, help="Load a packed video checkpoint")
    p.add_argument("--out", type=Path, default=Path("motion.gif"), help="GIF, RGB .npy or 1 KiB .bin")
    args = vars(p.parse_args())
    out = args.pop("out")
    if out.suffix.lower() == ".bin":
        if args["file"] is not None:
            p.error("Use --file with .gif or .npy output")
        out.write_bytes(video_weights())
    elif out.suffix.lower() == ".npy":
        np.save(out, generate_video(**args))
    elif out.suffix.lower() == ".gif":
        from PIL import Image
        seq = [Image.fromarray(im).resize((256, 256), Image.Resampling.NEAREST)
               for im in generate_video(**args)]
        times = np.diff(np.rint(np.arange(len(seq) + 1) * 100 / args["fps"])).astype(int)
        seq[0].save(out, save_all=True, append_images=seq[1:], loop=0,
                    duration=(10 * times).tolist(), optimize=False)
    else:
        p.error("Use .gif, .npy or .bin")


if __name__ == "__main__":
    main()
