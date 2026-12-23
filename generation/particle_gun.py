"""Particle gun for CDC training data: prompt, displaced and vertex-pair muons.

Successor of DisplacedParticleGun.py (which needed a missing config module).
Follows the CAT Finder paper (arXiv:2411.13596, Sec. 4, Table 1):

- prompt:     from the origin, pt uniform, theta/phi uniform
- displaced:  starts at distance r3d from the origin along its own momentum
              direction; with ``angle`` the momentum is then rotated by a
              uniform angle about a random perpendicular axis ("angled")
- vertex:     pairs of opposite charge from one point at r3d along a random
              direction, with a uniform opening angle between the two

The kinematics (``draw_event``) are plain Python and take a random source, so
they can be checked without basf2. ``ParticleGunModule`` draws from basf2's
random generator (ROOT.gRandom, seeded by ``basf2.set_random_seed``), so one
seed reproduces a job exactly.
"""
import math

DEG = math.pi / 180.0


# --------------------------------------------------------------------------
# Kinematics, independent of basf2
# --------------------------------------------------------------------------


def unit(theta, phi):
    """Unit vector for polar angle theta and azimuth phi (radians)."""
    return (math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi), math.cos(theta))


def scale(v, s):
    return (v[0] * s, v[1] * s, v[2] * s)


def rotate(v, axis, angle):
    """Rotate v about the unit vector ``axis`` by ``angle`` (Rodrigues)."""
    c, s = math.cos(angle), math.sin(angle)
    ax, ay, az = axis
    dot = v[0] * ax + v[1] * ay + v[2] * az
    cross = (ay * v[2] - az * v[1], az * v[0] - ax * v[2], ax * v[1] - ay * v[0])
    return tuple(v[i] * c + cross[i] * s + axis[i] * dot * (1 - c) for i in range(3))


def random_perpendicular(d, rng):
    """A random unit vector perpendicular to the unit vector d."""
    # any vector not parallel to d, then Gram-Schmidt
    helper = (1.0, 0.0, 0.0) if abs(d[0]) < 0.9 else (0.0, 1.0, 0.0)
    dot = sum(helper[i] * d[i] for i in range(3))
    e1 = tuple(helper[i] - dot * d[i] for i in range(3))
    norm = math.sqrt(sum(x * x for x in e1))
    e1 = scale(e1, 1.0 / norm)
    e2 = (d[1] * e1[2] - d[2] * e1[1], d[2] * e1[0] - d[0] * e1[2], d[0] * e1[1] - d[1] * e1[0])
    psi = rng.uniform(0.0, 2.0 * math.pi)
    return tuple(e1[i] * math.cos(psi) + e2[i] * math.sin(psi) for i in range(3))


def count(component, rng):
    """Number of particles (or pairs, for kind vertex) of one component."""
    if "n_poisson" in component:
        return rng.poisson(component["n_poisson"])
    low, high = component["n"]
    return low + rng.integer(high - low + 1)


def direction(component, rng):
    theta = rng.uniform(*component["theta"]) * DEG
    phi = rng.uniform(*component.get("phi", (0.0, 360.0))) * DEG
    return theta, unit(theta, phi)


def draw_component(component, pdgs, rng):
    """Particles of one component as (pdg, momentum, vertex) tuples."""
    kind = component["kind"]
    out = []
    for _ in range(count(component, rng)):
        pdg = pdgs[rng.integer(len(pdgs))]
        theta, d = direction(component, rng)
        if kind == "prompt":
            pt = rng.uniform(*component["pt"])
            p = pt / math.sin(theta)
            out.append((charged(pdg, rng), scale(d, p), (0.0, 0.0, 0.0)))
        elif kind == "displaced":
            p = rng.uniform(*component["p"])
            vertex = scale(d, rng.uniform(*component["r3d"]))
            momentum_dir = d
            if "angle" in component:
                alpha = rng.uniform(*component["angle"]) * DEG
                momentum_dir = rotate(d, random_perpendicular(d, rng), alpha)
            out.append((charged(pdg, rng), scale(momentum_dir, p), vertex))
        elif kind == "vertex":
            vertex = scale(d, rng.uniform(*component["r3d"]))
            opening = rng.uniform(*component["opening"]) * DEG
            axis = random_perpendicular(d, rng)
            sign = 1 if rng.uniform(0.0, 1.0) < 0.5 else -1
            for half, s in ((opening / 2, sign), (-opening / 2, -sign)):
                p = rng.uniform(*component["p"])
                out.append((s * abs(pdg), scale(rotate(d, axis, half), p), vertex))
        else:
            raise ValueError(f"unknown component kind '{kind}'")
    return out


def charged(pdg, rng):
    """pdg with a random sign: particle or antiparticle with equal probability."""
    return abs(pdg) if rng.uniform(0.0, 1.0) < 0.5 else -abs(pdg)


def choose_sample(samples, rng):
    total = sum(s["weight"] for s in samples)
    x = rng.uniform(0.0, total)
    for sample in samples:
        x -= sample["weight"]
        if x < 0:
            return sample
    return samples[-1]


def draw_event(gun_cfg, rng, max_tries=100):
    """One event: (sample name, list of (pdg, momentum GeV, vertex cm)).

    Redraws if a sample happens to give no particle (possible with n ranges
    starting at 0 or Poisson counts), so every event has at least one.
    """
    pdgs = gun_cfg["particles"]
    for _ in range(max_tries):
        sample = choose_sample(gun_cfg["samples"], rng)
        particles = [p for c in sample["components"] for p in draw_component(c, pdgs, rng)]
        if particles:
            sigma = gun_cfg.get("vertex_smear", 0.0)
            if sigma > 0:  # one shift per event, so tracks from one point keep a common vertex
                shift = [rng.normal(sigma) for _ in range(3)]
                particles = [(pdg, p, tuple(x + s for x, s in zip(v, shift))) for pdg, p, v in particles]
            return sample["name"], particles
    raise RuntimeError("the gun configuration produced no particles in 100 tries")


# --------------------------------------------------------------------------
# basf2 module
# --------------------------------------------------------------------------


class RootRandom:
    """Random source backed by ROOT.gRandom (basf2's seeded generator)."""

    def __init__(self, generator):
        self.g = generator

    def uniform(self, low, high):
        return self.g.Uniform(low, high)

    def normal(self, sigma):
        return self.g.Gaus(0.0, sigma)

    def poisson(self, mean):
        return int(self.g.Poisson(mean))

    def integer(self, n):
        return int(self.g.Integer(n))


def make_module(gun_cfg):
    """The basf2 module; built in a function so this file imports without basf2."""
    import basf2
    import ROOT
    from ROOT import Belle2

    class ParticleGunModule(basf2.Module):
        """Adds the drawn particles to MCParticles as primaries for the simulation."""

        def __init__(self):
            super().__init__()
            self.set_name("CatParticleGun")
            self.samples = {}

        def initialize(self):
            self.mcparticles = Belle2.PyStoreArray("MCParticles")
            self.mcparticles.registerInDataStore()
            self.rng = RootRandom(ROOT.gRandom)

        def event(self):
            name, particles = draw_event(gun_cfg, self.rng)
            self.samples[name] = self.samples.get(name, 0) + 1
            for pdg, p, v in particles:
                mcp = self.mcparticles.appendNew()
                mcp.setStatus(Belle2.MCParticle.c_PrimaryParticle | Belle2.MCParticle.c_StableInGenerator)
                mcp.setPDG(pdg)
                mcp.setMassFromPDG()
                mcp.setMomentum(*p)
                mass = mcp.getMass()
                mcp.setEnergy(math.sqrt(p[0] ** 2 + p[1] ** 2 + p[2] ** 2 + mass**2))
                mcp.setProductionVertex(*v)
                mcp.setProductionTime(0.0)
                mcp.setDecayTime(float("inf"))
                mcp.setValidVertex(True)

        def terminate(self):
            basf2.B2INFO(f"CatParticleGun: events per sample {self.samples}")

    return ParticleGunModule()
