"""
Exact solutions from the paper
  "A family of transcritical exact solutions for the 2D nonlinear shallow
   water equations: draining vortex inspired by a black hole".

Steady transcritical vortex over an annular drain: the black hole (sink,
radial inflow) and the white hole (source, radial outflow), in physical units.

Equations (steady, axisymmetric, flat bed unless stated):
    radial flux   r h u = sign * q(r),  q(r) = q_inf * P((r - r1)/(r2 - r1)),
    swirl         v = Gamma / r,
    Bernoulli     g h + q^2/(2 r^2 h^2) + Gamma^2/(2 r^2) = g H.
P is a C^2 quintic step, so mass is removed (black hole) or added (white
hole) at the rate S(r) = q'(r)/r in r1 < r < r2. The head H is fixed by
requiring the depth to pass smoothly through the critical point r_h (the
horizon), where the radial Froude number is 1.

Contents
    DrainingVortex        the smooth state (black or white hole)
    step_water_level      flow over a circular bed step       (case a)
    jump_state, jump_water_level
                          white hole with a circular jump      (case b)
    translated_depth      vortex moving at constant speed      (case c)

Only numpy is needed.
"""

import math
import numpy as np

__all__ = ["DrainingVortex", "step_water_level", "jump_state",
           "jump_water_level", "translated_depth"]


def _quintic_step(x):
    """C^2 step: P(0) = 0, P(1) = 1, P' = P'' = 0 at both ends."""
    return x**3 * (10.0 - 15.0*x + 6.0*x*x)


def _quintic_step_deriv(x):
    return 30.0 * x*x * (1.0 - x)**2


def _bisect(f, lo, hi, n=200):
    """Root of f in [lo, hi]; f(lo) and f(hi) must differ in sign."""
    flo = f(lo)
    for _ in range(n):
        m = 0.5 * (lo + hi)
        if m == lo or m == hi:
            break
        fm = f(m)
        if (fm < 0.0) == (flo < 0.0):
            lo, flo = m, fm
        else:
            hi = m
    return 0.5 * (lo + hi)


class DrainingVortex:
    """Smooth transcritical vortex.

    hole = "black": sink, radial inflow (u < 0);
    hole = "white": source, radial outflow (u > 0).
    The black hole and the white hole have the same free surface h(r);
    only the sign of u differs.
    Raises ValueError if no smooth transcritical state exists.
    """

    def __init__(self, Gamma, q_inf, r1, r2, g=9.81, hole="black"):
        if hole not in ("black", "white"):
            raise ValueError('hole must be "black" or "white"')
        self.Gamma, self.q_inf, self.r1, self.r2, self.g = Gamma, q_inf, r1, r2, g
        self.hole = hole
        self.sign = -1.0 if hole == "black" else 1.0
        self._solve_head()

    @classmethod
    def from_invariants(cls, s, rho, g=9.81, r2=1.0, q_inf=0.0377, hole="black"):
        """State from the dimensionless groups
        s = Gamma / (r2^(2/3) (g q_inf)^(1/3)),  rho = r1 / r2."""
        Gamma = s * r2**(2.0/3.0) * (g * q_inf)**(1.0/3.0)
        return cls(Gamma, q_inf, rho * r2, r2, g, hole)

    # --- flux profile and sink ----------------------------------------
    def q(self, r):
        """Radial volume flux per radian, |r h u| [m^2/s]."""
        x = np.clip((r - self.r1) / (self.r2 - self.r1), 0.0, 1.0)
        return self.q_inf * _quintic_step(x)

    def sink(self, r):
        """Mass source strength S(r) = q'(r)/r [1/s], zero outside (r1, r2).
        Black hole: dh/dt = ... - S;  white hole: dh/dt = ... + S."""
        x = np.clip((r - self.r1) / (self.r2 - self.r1), 0.0, 1.0)
        return self.q_inf / (self.r2 - self.r1) * _quintic_step_deriv(x) / r

    # --- head and horizon ---------------------------------------------
    def hstar(self, r):
        """Critical depth (q^2 / (g r^2))^(1/3), where u^2 = g h."""
        return (self.q(r)**2 / (self.g * r * r)) ** (1.0/3.0)

    def G(self, r):
        """Critical head g h* + u*^2/2 + v^2/2 = (3/2) g h* + Gamma^2/(2 r^2).
        A smooth state needs G(r) <= g H everywhere, with equality at r_h."""
        return 1.5 * self.g * self.hstar(r) + self.Gamma**2 / (2.0 * r * r)

    def _solve_head(self):
        # r_h = maximum of G over r > r1: grid scan, then golden section
        grid = np.linspace(self.r1, 3.0 * self.r2, 20001)[1:]
        Gg = self.G(grid)
        i = int(np.argmax(Gg))
        a, b = grid[max(i - 1, 0)], grid[min(i + 1, grid.size - 1)]
        phi = (math.sqrt(5.0) - 1.0) / 2.0
        for _ in range(100):
            c, d = b - phi*(b - a), a + phi*(b - a)
            if self.G(c) > self.G(d):
                b = d
            else:
                a = c
        self.r_h = 0.5 * (a + b)
        self.H = self.G(self.r_h) / self.g
        self.h_h = self.hstar(self.r_h)

        # existence: the critical point must not sit at the inner edge,
        # and G must touch gH only at r_h
        edge = self.Gamma**2 / (2.0 * self.r1**2)
        if self.g * self.H <= edge * (1.0 + 1e-9):
            raise ValueError("no smooth transcritical state: gH = "
                             f"{self.g*self.H:.6g} <= Gamma^2/(2 r1^2) = {edge:.6g}")
        far = np.abs(grid - self.r_h) > 2.0 * (grid[1] - grid[0])
        if np.max(Gg[far]) >= self.g * self.H:
            raise ValueError("no smooth transcritical state: "
                             "G reaches gH away from r_h")

    # --- depth ---------------------------------------------------------
    def _F(self, h, r, H):
        return (self.g * h + self.q(r)**2 / (2.0 * r*r * h*h)
                + self.Gamma**2 / (2.0 * r*r) - self.g * H)

    def depth(self, r, branch="state", H=None):
        """Depth [m] at radius r (scalar).

        branch = "state": the smooth solution, subcritical for r >= r_h,
                          supercritical for r1 < r < r_h, dry for r <= r1;
                 "sub" / "super": the deep / shallow root at any r > r1.
        H: total head [m]; default is the state's head self.H."""
        if r <= self.r1:
            return 0.0
        H = self.H if H is None else H
        if branch == "state":
            branch = "sub" if r >= self.r_h else "super"
        hs = self.hstar(r)
        if self.G(r) > self.g * H * (1.0 + 1e-12):
            raise ValueError(f"no real depth at r = {r:.4g}: G > gH")
        f = lambda h: self._F(h, r, H)
        if branch == "sub":
            return _bisect(f, hs, H)
        # shallow bound: below it the radial kinetic term alone exceeds gH
        lo = 0.5 * self.q(r) / (r * math.sqrt(2.0*self.g*H - self.Gamma**2/(r*r)))
        return _bisect(f, lo, hs)

    def u(self, r, branch="state", H=None):
        """Radial velocity [m/s]: negative (black hole) or positive (white hole)."""
        h = self.depth(r, branch, H)
        return self.sign * self.q(r) / (r * h) if h > 0 else 0.0

    def v(self, r):
        """Azimuthal velocity [m/s]."""
        return self.Gamma / r

    def ergosurface(self):
        """Radius r_e > r_h where u^2 + v^2 = g h."""
        def f(r):
            h = self.depth(r, "sub")
            return ((self.q(r) / (r*h))**2 + self.v(r)**2) / (self.g * h) - 1.0
        return _bisect(f, self.r_h + 1e-9 * self.r2, 10.0 * self.r2)


# ----------------------------------------------------------------------
# (a) circular bed step
# ----------------------------------------------------------------------

def step_water_level(sol, rs, r_s, db):
    """Depth over a bed raised by db [m] for r >= r_s (flat for r < r_s),
    with r_s > r_h. The head is fixed at the horizon, so the inner flow is
    unchanged; beyond the step the subcritical root of
    g(h + b) + q^2/(2 r^2 h^2) + Gamma^2/(2 r^2) = gH is taken.
    The same for the black hole and the white hole. Returns h (not h + b)."""
    if r_s <= sol.r_h:
        raise ValueError("the step must lie outside the horizon")
    out = []
    for r in np.atleast_1d(rs):
        if r < r_s:
            out.append(sol.depth(r))
        else:
            out.append(sol.depth(r, "sub", H=sol.H - db))
    return np.array(out)


# ----------------------------------------------------------------------
# (b) circular jump
# ----------------------------------------------------------------------

def jump_state(sol, r_j):
    """Exact circular jump of the white hole (source flow) at r_j > r_h.

    The outflow stays on the supercritical root past r_h and jumps to the
    subcritical root. Upstream state 1 has head H; downstream state 2 follows
    from mass and radial momentum (h2/h1 = (sqrt(1 + 8 Fr1^2) - 1)/2,
    Fr1 = u1/sqrt(g h1)), with v continuous. Returns (h1, u1, h2, u2, H2, Fr1)."""
    if sol.hole != "white":
        raise ValueError("jumps are only given for the white hole")
    if not r_j > sol.r_h:
        raise ValueError("the jump must lie outside the horizon, r_j > r_h")
    g = sol.g
    h1 = sol.depth(r_j, "super")
    u1 = sol.q(r_j) / (r_j * h1)
    Fr1 = u1 / math.sqrt(g * h1)
    h2 = 0.5 * h1 * (math.sqrt(1.0 + 8.0 * Fr1**2) - 1.0)
    u2 = u1 * h1 / h2
    H2 = h2 + (u2**2 + sol.v(r_j)**2) / (2.0 * g)
    return h1, u1, h2, u2, H2, Fr1


def jump_water_level(sol, rs, r_j):
    """White-hole depth profile with a jump at r_j, and jump_state(sol, r_j):
    supercritical (head H) for r1 < r < r_j, subcritical with the lower
    head H2 beyond, dry for r <= r1."""
    st = jump_state(sol, r_j)
    H2 = st[4]
    out = []
    for r in np.atleast_1d(rs):
        if r <= sol.r1:
            out.append(0.0)
        elif r < r_j:
            out.append(sol.depth(r, "super"))
        else:
            out.append(sol.depth(r, "sub", H=H2))
    return np.array(out), st


# ----------------------------------------------------------------------
# (c) translating vortex
# ----------------------------------------------------------------------

def translated_depth(sol, x, y, t, x0=0.0, W=0.0):
    """Depth of the vortex whose centre (and drain) moves along x at speed W:
    h(x, y, t) = h_state(|(x - x0 - W t, y)|). By Galilean invariance this is
    exact, with velocity (u_r, v_theta) of the steady state plus (W, 0)."""
    r = np.hypot(np.asarray(x, float) - (x0 + W * t), np.asarray(y, float))
    return np.vectorize(sol.depth, otypes=[float])(r)
