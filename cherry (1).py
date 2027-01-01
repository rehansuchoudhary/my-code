"""A cherry tree lives through one whole year, and blooms again."""
import math

import numpy as np
import torch

import bloom
from bloom import CELL_H, CELL_W, DEV, GOLDEN, SIDES, T, grown, look, smooth, unit, write_rows

# ---- change these ----
PINK = (1.00, 0.63, 0.77)
BLUSH = (0.95, 0.09, 0.30)
GOLD = (1.00, 0.62, 0.22)
BARK = (0.22, 0.125, 0.105)
YOUNG = (0.30, 0.52, 0.10)
GREEN = (0.06, 0.36, 0.10)
AUTUMN = [(1.00, 0.36, 0.03), (0.95, 0.10, 0.03), (1.00, 0.58, 0.08), (0.75, 0.04, 0.05)]
CHERRY = (0.90, 0.01, 0.06)
SNOW = (0.62, 0.74, 0.95)
HOT = (1.00, 0.55, 0.62)

# the year:        spring     summer             autumn              winter             spring
YEAR = [0.0, 4.9, 6.3, 7.7, 8.8, 10.0, 10.9, 12.5, 13.8]
DIM = [(0.42, 0.12, 0.26)] * 2 + [(0.05, 0.26, 0.20)] * 2 + [(0.42, 0.15, 0.04)] * 2 + [(0.09, 0.22, 0.26)] * 2 + [(0.42, 0.12, 0.26)]
PALE = [(0.86, 0.50, 0.66)] * 2 + [(0.42, 0.74, 0.56)] * 2 + [(0.95, 0.58, 0.28)] * 2 + [(0.55, 0.70, 0.98)] * 2 + [(0.86, 0.50, 0.66)]
MEADOW = [(0.055, 0.115, 0.05)] * 2 + [(0.04, 0.14, 0.05)] * 2 + [(0.23, 0.12, 0.04)] * 3 + [(0.20, 0.12, 0.05)] + [(0.055, 0.115, 0.05)]

bloom.AIR.update(seed=223, wide=0.95, tall=1.10)
bloom.TONES.update(string=(255, 184, 206), number=(255, 206, 160), keyword=(255, 112, 160),
                   name=(255, 230, 238), operator=(186, 150, 166), line=(64, 30, 44))
bloom.CRISP, bloom.APERTURE = 1.0, 0.0020


def season(colors, t):
    return tuple(np.interp(t, YEAR, [c[k] for c in colors]) for k in range(3))


def ease(a, b, x):
    x = ((x - a) / (b - a)).clamp(0, 1)
    return x * x * (3 - 2 * x)


def hill(x, z):
    return -0.045 * (x * x + z * z) + 0.05 * torch.sin(1.3 * x + 1) * torch.sin(1.1 * z)


def spin(v, axis, angle):
    """Turn the vectors v around an axis."""
    c, s = angle.cos(), angle.sin()
    return v * c + torch.linalg.cross(axis.expand_as(v), v) * s + axis * (axis * v).sum(-1, keepdim=True) * (1 - c)


def facing(P, U, half, eye):
    """Turn a line of text towards the camera."""
    return U, unit(torch.linalg.cross(unit(eye - P), U)) * half


# ---- wood ----
class Branch:
    """A crooked way through the air. `far` is its distance from the root of the tree."""

    def __init__(self, way, thick, thin, far, level, early):
        self.way, self.thick, self.thin, self.far, self.level, self.early = way, thick, thin, far, level, early
        self.run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(way, axis=0), axis=1))]
        self.length = self.run[-1]

    def at(self, f):
        p = np.array([np.interp(f * self.length, self.run, self.way[:, k]) for k in range(3)])
        i = min(int(f * (len(self.way) - 1)), len(self.way) - 2)
        d = self.way[i + 1] - self.way[i]
        return p, d / np.linalg.norm(d), self.thick + (self.thin - self.thick) * f

    def born(self, f):
        """The low branch is ready first; everything else is written from the ground up."""
        d = self.far + f * self.length
        return -4 + 0.3 * d if self.early else 1.05 * (d - 1.25) + 0.1


def wander(rng, p, d, length, lift, crooked, n=26):
    """Walk in direction d, but never quite straight."""
    from scipy.ndimage import gaussian_filter1d
    noise = gaussian_filter1d(rng.normal(size=(n, 3)), 2.6, axis=0, mode="nearest") * 2.8 * crooked
    way = [np.array(p, float)]
    for k in range(n):
        low = max(0, 1.75 - way[-1][1])                 # branches never hang to the ground
        d = d + noise[k] * 0.35 + np.array([0, lift / n + 0.16 * low, 0])
        d = d / np.linalg.norm(d)
        way.append(way[-1] + d * length / n)
    return np.array(way)


def aside(rng, d, angle, turn):
    """A direction that leaves d by some angle."""
    a = np.cross(d, [0.0, 1.0, 0.13])
    a = a / np.linalg.norm(a)
    b = np.cross(d, a)
    out = d * math.cos(angle) + (a * math.cos(turn) + b * math.sin(turn)) * math.sin(angle)
    return out / np.linalg.norm(out)


def tree(rng):
    trunk, _ = bloom.curve([(0.02, -0.15, 0), (0.11, 0.35, 0.04), (-0.05, 0.85, -0.03), (0.09, 1.30, 0.03), (0.02, 1.72, -0.03)], 60)
    trunk = Branch(trunk, 0.200, 0.095, 0, 0, True)
    limbs, out = [], [trunk]
    for k in range(10):
        f = 0.56 + 0.44 * (k / 9) ** 0.9
        p, _, r = trunk.at(f)
        a, low = k * GOLDEN + 0.35, k == 0
        up = 0.42 if low else 0.42 + 1.30 * (k / 9) ** 1.6 + rng.uniform(-0.08, 0.08)
        d = np.array([math.sin(a), up, math.cos(a)])
        way = wander(rng, p, d / np.linalg.norm(d), 1.75 if low else rng.uniform(1.65, 2.0), 0.12, 0.20)
        limbs.append(Branch(way, r * 0.62, 0.026, trunk.far + f * trunk.length, 1, low))
    out += limbs
    for parents, count, share in ((limbs, 7, 0.46), (None, 5, 0.50)):
        young = []
        for b in parents or last:
            for k in range(count):
                f = 0.30 + 0.70 * (k + rng.uniform(0.2, 0.8)) / count
                p, d, r = b.at(f)
                d = aside(rng, d, rng.uniform(0.55, 1.0), k * GOLDEN + rng.uniform(-0.5, 0.5))
                long = b.length * share * rng.uniform(0.75, 1.15) * (1.25 - 0.55 * f)
                way = wander(rng, p, d, long, -0.10 if b.level == 2 else 0.22, 0.26)
                young.append(Branch(way, r * 0.66, 0.0085 if b.level == 2 else 0.013, b.far + f * b.length, b.level + 1, b.early))
        out, last = out + young, young
    tip, front = limbs[0].at(1.0)[0], np.array([math.sin(0.35), 0, math.cos(0.35)])
    return [b for b in out if not (b.early and b.level > 1 and ((b.way - tip) @ front).max() > -0.12)]      # a free view for the first flower


def skin(b, scale, grow=1.0, extra=0.0, top=False):
    """Wrap a branch in rows of text."""
    n = len(b.way)
    way, step = T(b.way), T(np.gradient(b.way, axis=0))
    step = unit(step)
    side = [unit(torch.linalg.cross(step[0], T([0.31, 0.22, 0.92])))]
    for k in range(1, n):                               # carry one side along, so that the bark never twists
        side.append(unit(side[-1] - step[k] * (side[-1] * step[k]).sum()))
    side = torch.stack(side)
    other = torch.linalg.cross(step, side)
    cw, ch = CELL_W * scale, CELL_H * scale
    mean = (0.6 * b.thick + 0.4 * b.thin) * grow + extra
    rows = max(3, round(2 * math.pi * mean / ch))
    x, y, c = write_rows(b.length / 2, (rows + 0.5) * ch, cw, ch, int(b.far * 40) % 18)
    f, a = T(x / b.length + 0.5), T(y / (rows * ch) * 2 * math.pi)

    def fn(f, a):
        k = (f * (n - 1)).clamp(0, n - 1.001)
        i = k.long()
        w = (k - i)[:, None]
        r = (b.thick + (b.thin - b.thick) * f ** 0.8) * grow + extra
        if b.level == 0:                                # roots and ridges
            r = r * (1 + 0.75 * (1 - f) ** 9 * (1 + 0.35 * torch.sin(5 * a)) + 0.07 * torch.sin(4 * a + 6 * f) + 0.04 * torch.sin(9 * a - 9 * f))
        out = torch.lerp(side[i], side[i + 1], w) * a.cos()[:, None] + torch.lerp(other[i], other[i + 1], w) * a.sin()[:, None]
        return torch.lerp(way[i], way[i + 1], w) + out * r[:, None], out
    P, out = fn(f, a)
    U, V = fn(f + cw / 2 / b.length, a)[0] - P, fn(f, a + math.pi / rows)[0] - P
    ring = 0.5 + 0.5 * torch.sin(f * b.length * 46 + 1.5 * torch.sin(2 * a))        # cherry bark has pale rings
    col = T(BARK) * (0.72 + 0.65 * ring ** 5 + 0.25 * b.level)[:, None]
    cells = P, U, V, col, T(c).long(), T(b.born(f.cpu().numpy()))
    if top:
        m = out[:, 1] > 0.30
        cells = tuple(q[m] for q in cells)
    return cells


# ---- everything that can fall ----
class Falling:
    """Petals, leaves and cherries: they hold on, let go, sail away, and lie in the grass."""

    def __init__(self, rng, shape, leave, speed, wind, gone):
        self.leave = T(leave)
        self.speed, self.wind = T(rng.uniform(*speed, shape)), T(rng.uniform(*wind, shape))
        self.phase, self.pace = T(rng.uniform(0, 6.28, shape)), T(rng.uniform(2.0, 4.5, shape))
        self.axis = unit(T(rng.normal(size=(*shape, 3))))
        self.gone = T(rng.uniform(*gone, shape))

    def move(self, t, mid):
        """Where each piece is now, how far it has turned, how flat it lies, how much is left of it."""
        x0, y0, z0 = mid.unbind(-1)
        age = (t - self.leave).clamp_min(0)
        s = ((y0 - hill(x0 + self.wind, z0)) / self.speed).clamp_min(0.05)
        land = (s + (s * s + 2 * s).sqrt()) / 2
        a = torch.minimum(age, land)
        sway = 0.16 * (torch.sin(self.pace * a + self.phase) - self.phase.sin()) * (a / 0.6).clamp(0, 1)
        x, z = x0 + self.wind * a + sway, z0 + 0.35 * self.wind * a * self.phase.cos() + 0.7 * sway
        y = y0 - self.speed * a * a / (a + 0.5)
        lie = ease(-0.25, 0.10, age - land)
        y = torch.maximum(y, hill(x, z) + 0.035)
        left = 1 - ease(0.0, 0.9, age - land - self.gone)
        return torch.stack([x, y, z], -1), self.pace * a * 1.1, lie, left

    def carry(self, t, mid, P, U, V):
        """Move whole pieces; P, U, V hold one more dimension: the letters of each piece."""
        to, angle, lie, left = self.move(t, mid)
        axis, angle = self.axis[..., None, :], angle[..., None, None]
        press = 1 - (0.85 * lie)[..., None, None] * T([0, 1, 0])
        P, U, V = (spin(q, axis, angle) * press for q in (P - mid[..., None, :], U, V))
        left = left[..., None, None]
        return to[..., None, :] + P * left, U * left, V * left, left[..., 0].expand(P.shape[:-1])


class Blossoms:
    """Many cherry blossoms at once: five notched petals, threads with golden tips, a thin green stalk."""

    def __init__(self, rng, spots, ways, size, fine, opens, leaves, gone=(0.5, 1.6)):
        n = len(spots)
        self.spot, self.size, self.open = T(spots), T(size)[:, None, None, None], T(opens)
        A = unit(T(ways))
        E = unit(torch.linalg.cross(A, T(rng.normal(size=(n, 3)))))
        self.E, self.A, self.N = E, A, torch.linalg.cross(E, A)
        s = float(np.mean(size))
        self.cw, self.ch = CELL_W * fine / s, CELL_H * fine / s
        x, y, c = write_rows(0.62, 1.0 + self.ch, self.cw, self.ch, 3)
        u = y - 0.3 * self.ch
        keep = (np.abs(x) < 0.45 * np.sin(np.pi * np.clip(u, 0, 1) ** 1.05 * 0.93) ** 0.70 + 0.03) & (u < 1.0 - 0.24 * np.exp(-(x / 0.09) ** 2))
        self.u, self.w, self.c = T(u[keep]), T(x[keep]), T(c[keep]).long()
        self.az = T(np.arange(5) * 2 * math.pi / 5 + rng.normal(0, 0.07, (n, 5)))[..., None]
        self.lean, self.ph = T(rng.normal(0, 0.12, (n, 5)))[..., None], T(rng.uniform(0, 6.28, (n, 5)))[..., None]
        self.full, tint = T(rng.uniform(0.80, 1.0, (n, 1, 1))), T(rng.uniform(0.0, 0.35, (n, 1, 1, 1)))
        edge = (self.w.abs() / (0.45 * (math.pi * self.u.clamp(0, 1) ** 1.05 * 0.93).sin().clamp_min(0.05) ** 0.70)).clamp(0, 1)
        deep = (0.95 * torch.exp(-self.u / 0.20) + 0.10 * torch.sin(26 * self.w) ** 2)[:, None]
        self.col = torch.lerp(torch.lerp(T(PINK), T(BLUSH), tint), T(BLUSH), deep.clamp(0, 1)) * (0.42 + 0.35 * self.u + 0.75 * edge ** 3)[:, None]
        self.fall = Falling(rng, (n, 5), np.asarray(leaves), (2.0, 3.1), (0.15, 0.95), gone)
        self.last = self.fall.leave.amax(1)
        k, m = (22, 7) if fine < 0.5 else (9, 3)                       # threads, letters in each
        self.ts = (torch.arange(m, device=DEV) + 0.5) / m
        self.ta = T(np.arange(k) * GOLDEN + rng.uniform(0, 6.28, (n, 1)))[..., None]
        self.to, self.tl = T(rng.uniform(0.15, 0.95, (n, k)))[..., None], T(rng.uniform(0.34, 0.52, (n, k)))[..., None]
        self.tc = T(np.stack([bloom.line(m, j) for j in range(k)])).long() * (1 + SIDES)

    def world(self, q, c):
        d = (1,) * (q.dim() - 2)
        E, A, N = (v.view(-1, *d, 3) for v in (self.E, self.A, self.N))
        return c.view(-1, *d, 3) + self.size.view(-1, *d, 1) * (q[..., :1] * E + q[..., 1:2] * A + q[..., 2:] * N)

    def petal(self, u, w, o):
        """A petal unfolds from the bud, cupped, with a soft ripple along its edge."""
        a0 = 0.10 + (1.05 + self.lean) * o
        a = a0 + 0.42 * o * u
        r, h = 0.05 + u * (a0 + 0.21 * o * u).sin(), 0.05 + u * (a0 + 0.21 * o * u).cos()
        lift = (0.9 - 0.45 * o) * w * w + 0.10 * o * w.abs() * torch.sin(8 * u + self.ph + 2 * w.sign()) * u
        r, h, w = r - lift * a.cos(), h + lift * a.sin(), w * (0.40 + 0.60 * o)
        c, s = self.az.cos(), self.az.sin()
        return torch.stack([r * c - w * s, h + 0 * c, r * s + w * c], -1)

    def cells(self, t, eye, sway):
        on = (t > self.open) & (t < self.last + 6.5)
        if not on.any():
            return []
        o = (self.full * ease(0.0, 1.5, t - self.open - 0.1)[:, None, None])
        spot = self.spot + sway(self.spot, t)
        P = self.world(self.petal(self.u, self.w, o), spot)
        U = self.world(self.petal(self.u, self.w + self.cw / 2, o), spot) - P
        V = self.world(self.petal(self.u + self.ch / 2, self.w, o), spot) - P
        mid = self.world(self.petal(T([0.5]), T([0.0]), o), spot)[:, :, 0]
        P, U, V, left = self.fall.carry(t, mid, P, U, V)
        born = self.open[:, None, None] + 0.45 * self.u
        m = (left > 0.02) & on[:, None, None]
        out = [grown(tuple(q[m] for q in (P, U, V, self.col.expand_as(P), self.c.expand(left.shape), born.expand(left.shape))), t, HOT)]
        rest = (1 - ease(0.1, 0.9, t - self.last))[:, None, None]           # threads and stalk stay a little longer
        on = on & (rest[:, 0, 0] > 0.02)

        def thread(s):
            a, k = self.to * o * (0.6 + 0.4 * s), s * self.tl * (0.3 + 0.7 * o)
            return self.world(torch.stack([k * a.sin() * self.ta.cos(), 0.06 + k * a.cos(), k * a.sin() * self.ta.sin()], -1), spot)
        P = thread(self.ts)
        U = (thread(self.ts + 0.5 / len(self.ts)) - P) * rest[..., None]
        tip = (torch.arange(len(self.ts), device=DEV) == len(self.ts) - 1).float()
        U, V = facing(P, U, 0.030 * self.size * (0.8 + 1.3 * tip[:, None]) * rest[..., None], eye)
        col = torch.lerp(T(BLUSH) * 0.9, T(GOLD) * 1.3, tip[:, None])
        m = on[:, None, None].expand(P.shape[:-1])
        out.append(grown(tuple(q[m] for q in (P, U, V, col.expand_as(P), self.tc.expand(P.shape[:-1]), (self.open[:, None, None] + 0.5 + 0.4 * self.ts).expand(P.shape[:-1]))), t, HOT))
        return out


class Leaves:
    """Leaves hang from the twigs, turn red from the ground up, and go with the wind."""

    def __init__(self, rng, spots, ways, size, opens, leave):
        n = len(spots)
        self.spot, self.size, self.open = T(spots), T(size)[:, None, None], T(opens)
        d = unit(T(ways) + T([0, -0.45, 0]))
        s = unit(torch.linalg.cross(d, T(rng.normal(size=(n, 3)) * 0.4 + [0, 1, 0])))
        self.d, self.s, self.n = (q[:, None] for q in (d, s, torch.linalg.cross(s, d)))
        z = float(np.mean(size))
        self.cw, self.ch = CELL_W / z, CELL_H / z
        x, y, c = write_rows(0.40, 1.0, self.cw, self.ch, 9)
        keep = np.abs(x) < 0.31 * np.sin(np.pi * y ** 0.85) ** 0.8 + 0.02
        self.u, self.w, self.c = T(y[keep]), T(x[keep]), T(c[keep]).long()
        self.curl, self.shade = T(rng.uniform(0.1, 0.55, (n, 1))), T(rng.uniform(0.65, 1.25, (n, 1, 1)))
        self.red = T(np.array(AUTUMN)[rng.integers(4, size=n)])[:, None]
        self.turn = T(7.3 + 0.28 * (np.asarray(spots)[:, 1] - 1) + rng.uniform(0, 0.5, n))
        self.fall = Falling(rng, (n,), leave, (2.0, 3.0), (0.1, 0.9), (0.3, 1.1))

    def cells(self, t, eye, sway):
        on = (t > self.open) & (t < self.fall.leave + 7)
        if not on.any():
            return []
        k = ease(0.0, 1.0, t - self.open)[:, None, None]
        spot = (self.spot + sway(self.spot, t))[:, None]

        def fn(u, w):
            bend = self.curl * u * u + 0.05 * torch.sin(3.0 * t + 9 * self.curl) * u
            up = 0.75 * w.abs() - bend + 0.03 * torch.sin(14 * u) * w.sign() * w.abs() * 4
            return spot + self.size * (0.25 + 0.75 * k) * (self.d * u[:, None] + self.s * w[:, None] + self.n * up[..., None])
        P = fn(self.u, self.w)
        U, V = fn(self.u, self.w + self.cw / 2) - P, fn(self.u + self.ch / 2, self.w) - P
        P, U, V, left = self.fall.carry(t, P.mean(1), P, U, V)
        vein = 0.75 + 0.7 * torch.exp(-(self.w / 0.05) ** 2)[:, None]
        green = torch.lerp(T(YOUNG), T(GREEN), ease(0.5, 2.0, t - self.open)[:, None, None])
        col = torch.lerp(green, self.red, ease(0.0, 0.9, t - self.turn)[:, None, None]) * self.shade * vein
        m = (left > 0.02) & on[:, None]
        return [grown(tuple(q[m] for q in (P, U, V, col, self.c.expand(left.shape), (self.open[:, None] + 0.35 * self.u).expand(left.shape))), t, YOUNG)]


class Cherries:
    """Pairs of cherries on long stalks: one summer long."""

    def __init__(self, rng, spots, opens, leave):
        n = len(spots)
        self.spot, self.open = T(spots), T(opens)
        self.drop = T(np.stack([rng.normal(0, 0.07, n), -rng.uniform(0.16, 0.24, n), rng.normal(0, 0.07, n)], 1))
        r = self.r = 0.042
        x, y, c = write_rows(math.pi * r, math.pi * r, CELL_W * 0.8, CELL_H * 0.8, 5)
        keep = np.abs(x) < math.pi * r * np.sin(y / r) + CELL_W * 0.3
        x, y, self.c = x[keep], y[keep], T(c[keep]).long()

        def ball(x, y):
            b = np.clip(y / r, 0.02, 3.12)
            a = x / r / np.maximum(np.sin(b), 0.15)
            return T(np.stack([np.sin(b) * np.sin(a), -np.cos(b) * 0.95, np.sin(b) * np.cos(a)], 1) * r)
        self.P = ball(x, y)
        self.U, self.V = ball(x + CELL_W * 0.4, y) - self.P, ball(x, y + CELL_H * 0.4) - self.P
        self.fall = Falling(rng, (n,), leave, (3.0, 3.8), (-0.1, 0.3), (0.3, 1.2))
        self.line = T(bloom.line(8, 2)).long() * (1 + SIDES)

    def cells(self, t, eye, sway):
        on = (t > self.open) & (t < self.fall.leave + 5)
        if not on.any():
            return []
        k = ease(0.0, 1.1, t - self.open)[:, None]
        top = self.spot + sway(self.spot, t)
        mid = top + self.drop * (0.3 + 0.7 * k) + T([0.02 * math.sin(2.2 * t), 0, 0])
        P, U, V, left = self.fall.carry(t, mid, mid[:, None] + self.P * k[..., None], self.U * k[..., None], self.V * k[..., None])
        col = torch.lerp(T(YOUNG), T(CHERRY), ease(0.3, 1.0, t - self.open)[:, None, None]).expand_as(P)
        m = (left > 0.02) & on[:, None]
        out = [grown(tuple(q[m] for q in (P, U, V, col, self.c.expand(left.shape), self.open[:, None].expand(left.shape))), t, CHERRY)]
        stay = 1 - ease(0.0, 0.8, t - self.fall.leave)
        s, m = (torch.arange(8, device=DEV) + 0.5) / 8, on & (stay > 0.02)
        s = s[None, :, None]
        way = (mid - top)[:, None]
        P = top[:, None] + way * s + T([0.05, 0, 0]) * s * (1 - s)
        U, V = facing(P, way.expand_as(P) / 16, (0.011 * stay)[:, None, None], eye)
        P, U, V = (q[m] for q in (P, U * stay[:, None, None], V))
        out.append((P.reshape(-1, 3), U.reshape(-1, 3), V.reshape(-1, 3), (T(YOUNG) * 0.8).expand(P.numel() // 3, 3), self.line.repeat(len(P))))
        return out


# ---- the hill, the grass, the snow ----
class Meadow:
    def __init__(self, rng):
        cw, ch = CELL_W * 1.6, CELL_H * 1.6
        x, y, c = write_rows(6.5, 13, cw, ch)
        m = np.hypot(x, y - 6.5) < 6.5
        x, z, self.c = T(x[m]), T(6.5 - y[m]), T(c[m]).long()
        fn = lambda x, z: torch.stack([x, hill(x, z), z], -1)
        self.P = fn(x, z)
        self.U, self.V = fn(x + cw / 2, z) - self.P, fn(x, z - ch / 2) - self.P
        far = torch.hypot(x, z)
        self.born = -1.5 + 0.55 * far
        self.tone = (0.75 + 0.35 * torch.sin(2.1 * x + 1.4 * torch.sin(1.7 * z)))[:, None]
        self.when = 9.9 + 0.8 * torch.rand(len(x), device=DEV, generator=torch.Generator(DEV).manual_seed(3)) + 0.10 * far
        cols = {k: [] for k in "x z s end az lean tone c born".split()}
        for _ in range(520):
            a, r = rng.uniform(0, 6.28), 0.25 + 3.6 * rng.random() ** 0.7
            for _ in range(rng.integers(5, 11)):
                end = rng.uniform(0.10, 0.30)
                n = max(4, int(end / (CELL_W * 0.9)))
                row = dict(x=r * math.sin(a) + rng.normal(0, 0.05), z=r * math.cos(a) + rng.normal(0, 0.05), s=(np.arange(n) + 0.5) / n, end=end,
                           az=rng.uniform(0, 6.28), lean=rng.uniform(0.3, 1.0), tone=rng.uniform(0.8, 1.9), c=bloom.line(n, rng.integers(99)), born=-1.0 + 0.55 * r)
                for k, v in row.items():
                    cols[k].append(np.broadcast_to(v, n))
        self.g = {k: T(np.concatenate(v)) for k, v in cols.items()}
        self.g["y"] = hill(self.g["x"], self.g["z"])

    def cells(self, t, eye):
        base, melt = T(season(MEADOW, t)), smooth(12.5, 13.9, t)
        white = ease(0.0, 0.8, t - self.when)[:, None] * (1 - melt)
        col = torch.lerp(base * self.tone, T(SNOW) * 0.62 * (0.8 + 0.2 * self.tone), white)
        g, low = self.g, 1 - 0.75 * smooth(10.4, 11.8, t) * (1 - melt)

        def blade(s):
            out = g["lean"] * s * s * g["end"] + 0.03 * torch.sin(2.0 * t + 1.5 * g["x"]) * s * s
            return torch.stack([g["x"] + out * g["az"].cos(), g["y"] + low * g["end"] * (s - 0.3 * g["lean"] * s ** 3), g["z"] + out * g["az"].sin()], -1)
        P = blade(g["s"])
        U, V = facing(P, blade(g["s"] + CELL_W * 0.45 / g["end"]) - P, (CELL_H * 0.42 * (1.15 - g["s"]))[:, None], eye)
        tint = torch.lerp(base * 1.25, T(SNOW) * 0.6, 0.6 * smooth(10.6, 11.8, t) * (1 - melt)) * (g["tone"] * (0.6 + 0.8 * g["s"]))[:, None]
        return [grown((self.P, self.U, self.V, col, self.c, self.born), t, HOT), grown((P, U, V, tint, g["c"].long() * (1 + SIDES), g["born"] + g["s"]), t, HOT)]


class Snowfall:
    """Six-armed stars, every arm a few letters long."""

    def __init__(self, rng, count=620):
        self.a = T(rng.uniform(0, 6.28, count))
        self.r = T(4.2 * rng.random(count) ** 0.5)
        self.start, self.speed = T(rng.uniform(8.6, 11.0, count)), T(rng.uniform(1.6, 2.4, count))
        self.size, self.x = T(rng.uniform(0.013, 0.030, count)), unit(T(rng.normal(size=(count, 3))))
        self.y = unit(torch.linalg.cross(self.x, T(rng.normal(size=(count, 3)))))
        arm, k = np.arange(18) // 3 * math.pi / 3, np.arange(18) % 3 + 0.75
        self.arm = T(np.stack([np.cos(arm), np.sin(arm)], 1)), T(k)[:, None]
        self.c = T(np.tile(bloom.WORDS[0][[0, 2, 3]], 6)).long() * (1 + SIDES)

    def cells(self, t):
        age = t - self.start
        x, z = self.r * self.a.sin() + 0.18 * torch.sin(1.4 * age + self.a) + 0.25 * age, self.r * self.a.cos() + 0.12 * torch.cos(1.2 * age + 2 * self.a)
        y = 5.0 - self.speed * age
        power = ease(0.0, 0.6, age) * ease(0.0, 0.35, y - hill(x, z))
        m = (age > 0) & (power > 0.02)
        if not m.any():
            return []
        c, n = torch.stack([x, y, z], -1)[m][:, None], int(m.sum())
        turn, axis = (0.9 * age + self.a)[m][:, None], torch.linalg.cross(self.x, self.y)[m]
        X, Y = spin(self.x[m], axis, turn)[:, None], spin(self.y[m], axis, turn)[:, None]
        (cs, k), size = self.arm, (self.size * power)[m][:, None, None]
        d, e = X * cs[:, :1] + Y * cs[:, 1:], Y * cs[:, :1] - X * cs[:, 1:]
        P, U, V = c + d * k * size, d * size * 0.5, e * size * 0.42
        return [(P.reshape(-1, 3), U.reshape(-1, 3), V.reshape(-1, 3), (T(SNOW) * 1.15).expand(n * 18, 3), self.c.repeat(n))]


# ---- the scene ----
class Year:
    def __init__(self):
        from scipy.interpolate import PchipInterpolator
        rng = np.random.default_rng(bloom.SEED + 12)
        wood = tree(rng)
        self.wood = tuple(torch.cat(c) for c in zip(*[skin(b, 0.42 if b.early and b.level else (1.0, 0.85, 0.72, 0.62)[b.level]) for b in wood]))
        self.white = tuple(torch.cat(c) for c in zip(*[skin(b, (1.0, 0.85, 0.75, 0.70)[b.level], 1.12, 0.018, True) for b in wood]))
        n = len(self.white[0])
        self.lands = 10.0 + 1.2 * T(rng.random(n)) ** 0.8
        self.melts = 12.45 + 0.9 * T(rng.random(n))
        # where flowers and leaves sit
        near, far, green, hang = [], [], [], []
        for b in wood:
            if b.level < 1:
                continue
            count = b.length * (0, 5, 9, 12)[b.level] * (0.75 if b.early else 1)
            for f in (np.arange(int(count)) + rng.random(int(count))) / max(count, 1):
                if b.level == 1 and f < 0.45:
                    continue
                p, d, r = b.at(f)
                way = aside(rng, d, rng.uniform(0.8, 1.7), rng.uniform(0, 6.28)) + [0, 0.12, 0]
                for _ in range(rng.integers(1, 4)):
                    w = way + rng.normal(0, 0.45, 3)
                    w = w / np.linalg.norm(w)
                    (near if b.early else far).append((p + w * (r + rng.uniform(0.05, 0.12)), w, b.born(f)))
                for _ in range(2):
                    w = aside(rng, d, rng.uniform(0.6, 1.5), rng.uniform(0, 6.28))
                    green.append((p + w * r, w, 0))
                if rng.random() < 0.06:
                    hang += [(p, w, 0)] * 2
        tip = wood[1].at(1.0)[0]
        self.batches = []
        side = math.atan2(tip[0], tip[2])
        front, east = np.array([math.sin(side), 0.25, math.cos(side)]), np.array([math.cos(side), 0, -math.sin(side)])
        up = np.array([0, 1.0, 0])
        star = [(tip + 0.06 * front, front, -9), (tip - 0.17 * east + 0.09 * up, front - 0.6 * east + 0.5 * up, -9), (tip + 0.15 * east + 0.12 * up - 0.08 * front, front + 0.8 * east + 0.7 * up, -9),
                (tip + 0.10 * east - 0.17 * up - 0.03 * front, front + 0.5 * east - 0.6 * up, -9), (tip - 0.12 * east - 0.14 * up - 0.10 * front, front - 0.7 * east - 0.5 * up, -9)]
        near = [q for q in near if (q[0] - tip) @ front < -0.16]
        for spots, fine, wide in ((star, 0.30, 1.35), (near, 0.50, 1.1), (far, 1.0, 1.0)):
            P, w, b = (np.array(q) for q in zip(*spots))
            n = len(P)
            b = np.where(b < 0, -1.45 + (3.6 if fine == 0.30 else 1.0) * np.linalg.norm(P - tip, axis=1) + rng.uniform(-0.15, 0.15, n), b + rng.uniform(0.1, 0.7, n))
            size = rng.uniform(0.080, 0.108, n) * wide
            self.batches.append(Blossoms(rng, P, w, size, fine, b, rng.uniform(4.5, 5.9, (n, 1)) + rng.uniform(0, 0.35, (n, 5))))
            again = 12.35 + 0.27 * (P[:, 1] - 0.8) + rng.uniform(0, 0.45, n)
            self.batches.append(Blossoms(rng, P, w, size, max(fine, 0.6), again, np.where(rng.random((n, 5)) < 0.05, rng.uniform(13.9, 15.5, (n, 5)), 99)))
        P, w, _ = (np.array(q) for q in zip(*green))
        n = len(P)
        self.batches.append(Leaves(rng, P, w, rng.uniform(0.15, 0.22, n), 4.9 + 0.30 * (P[:, 1] - 0.8) + rng.uniform(0, 0.7, n), rng.uniform(8.8, 10.2, n)))
        P = np.array([q[0] for q in hang])
        self.batches.append(Cherries(rng, P, rng.uniform(5.8, 6.5, len(P)), rng.uniform(7.7, 8.8, len(P))))
        self.meadow, self.snow = Meadow(rng), Snowfall(rng)
        tip, side = tip + 0.06 * front, math.degrees(side)
        keys = np.array([  # time, target x y z, distance, turned by, height in degrees
            (0.0, *tip, 0.50, side + 4, 12),
            (1.0, *tip, 0.68, side + 9, 10),
            (2.6, *(0.55 * tip + [0, 0.55, 0]), 3.4, side + 34, 3),
            (4.6, 0.0, 1.85, 0, 7.7, side + 85, 3),
            (7.4, 0.0, 1.95, 0, 7.6, side + 150, 5),
            (10.4, 0.0, 1.90, 0, 7.8, side + 222, 6),
            (12.6, 0.0, 1.95, 0, 7.7, side + 275, 4),
            (15.0, 0.0, 2.00, 0, 7.3, side + 330, 2)])
        keys[:, 4] = np.log(keys[:, 4])
        self.path = PchipInterpolator(keys[:, 0], keys[:, 1:])

    def place(self, t):
        x, y, z, d, a, e = self.path(t)
        d, a, e = math.exp(d), math.radians(a), math.radians(e)
        return (x + d * math.sin(a) * math.cos(e), y + d * math.sin(e), z + d * math.cos(a) * math.cos(e)), (x, y, z), d

    def view(self, t):
        eye, at, _ = self.place(t)
        return look(eye, at)

    @staticmethod
    def sway(p, t):
        """The wind moves the outer twigs, never the trunk."""
        k = 0.022 * (torch.hypot(p[:, 0], p[:, 2]) + 0.3 * (p[:, 1] - 1.2).clamp_min(0)) ** 1.3
        a = 1.5 * t + 0.9 * p[:, 0] + 0.6 * p[:, 1]
        return torch.stack([k * a.sin(), 0.35 * k * (1.4 * a + 1).sin(), 0.6 * k * (0.8 * a + 2).cos()], -1)

    def shot(self, t):
        cam, d = self.view(t), self.place(t)[2]
        P, U, V, col, c, born = self.wood
        out = [grown((P + self.sway(P, t), U, V, col, c, born), t, HOT)]
        if t > 9.9:
            P, U, V, _, c, _ = self.white
            k = (ease(0.0, 0.7, t - self.lands) * (1 - ease(0.0, 0.7, t - self.melts)))[:, None]
            m = k[:, 0] > 0.03
            out.append(((P + self.sway(P, t) + T([0, 0.012, 0]) * k)[m], (U * k)[m], (V * k)[m], (T(SNOW) * 1.5).expand_as(P)[m], c[m]))
        for b in self.batches:
            out += b.cells(t, cam[0], self.sway)
        return bloom.draw(out + self.meadow.cells(t, cam[0]) + self.snow.cells(t), cam, (d + 1.5, d + 8))

    def frame(self, t):
        bloom.AIR.update(dim=season(DIM, t), pale=season(PALE, t))
        d = self.place(t)[2]
        img, emit, cover = bloom.expose(self.shot, t, d, self.view)
        stage = bloom.finish(img, emit * (0.70 + 0.35 * smooth(1.0, 6.0, d)), 1 + 1.3 * math.exp(-d / 1.3))
        return bloom.develop(stage + (1 - stage) * bloom.backdrop(t) * (1 - cover), t)


if __name__ == "__main__":
    bloom.main(Year, "cherry.mp4")
