"""Local-only product readers and unrepaired graph construction."""
from pathlib import Path
import math,gzip
from collections import defaultdict
from datetime import datetime,timedelta
import numpy as np
from sgp4.api import Satrec,jday
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
DATA=Path(__file__).resolve().parents[1]/'data'
PRECOMP,PREEDGES=[],[]
GROUND = [
    ("Beijing", 39.9042, 116.4074, 43.5),
    ("Shanghai", 31.2304, 121.4737, 4.0),
    ("Guangzhou", 23.1291, 113.2644, 21.0),
    ("Chengdu", 30.5728, 104.0668, 500.0),
    ("Harbin", 45.8038, 126.5349, 150.0),
    ("Urumqi", 43.8256, 87.6168, 800.0),
    ("Kunming", 25.0389, 102.7183, 1890.0),
    ("Wuhan", 30.5928, 114.3055, 23.0),
]
AIR = [name for name, *_ in GROUND[:4]]


# --------------------------------------------------------------------- geometry
def geodetic_to_ecef(lat_deg, lon_deg, h_m):
    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    n = a / math.sqrt(1.0 - e2 * math.sin(lat) ** 2)
    x = (n + h_m) * math.cos(lat) * math.cos(lon)
    y = (n + h_m) * math.cos(lat) * math.sin(lon)
    z = (n * (1.0 - e2) + h_m) * math.sin(lat)
    return np.array([x, y, z]) / 1000.0          # km


def teme_to_ecef(r_teme, jd, fr):
    """Rotate a TEME position into ECEF with the IAU-82 GMST."""
    t = ((jd + fr) - 2451545.0) / 36525.0
    gmst = (280.46061837 + 360.98564736629 * ((jd + fr) - 2451545.0)
            + 0.000387933 * t * t - t * t * t / 38710000.0)
    th = math.radians(gmst % 360.0)
    c, s = math.cos(th), math.sin(th)
    return np.array([c * r_teme[0] + s * r_teme[1],
                     -s * r_teme[0] + c * r_teme[1],
                     r_teme[2]])


def read_tle(path: Path):
    lines = [x.strip() for x in path.read_text(encoding="latin-1").splitlines()
             if x.strip()]
    sats = []
    i = 0
    while i + 2 < len(lines):
        if lines[i + 1].startswith("1 ") and lines[i + 2].startswith("2 "):
            sats.append(Satrec.twoline2rv(lines[i + 1], lines[i + 2]))
            i += 3
        else:
            i += 1
    return sats


def parse_circular_t(path: Path, partial=False):
    lines = path.read_text(encoding="latin-1").splitlines()
    start = next(i for i, x in enumerate(lines) if x.startswith("1 - Difference"))
    end = next((i for i in range(start + 1, len(lines))
                if lines[i].startswith("2 -")), len(lines))
    block = lines[start:end]
    mjd = None
    for x in block:
        if "MJD" in x[:14]:
            nums = [int(v) for v in x.split() if v.isdigit() and len(v) == 5]
            if len(nums) >= 6:
                mjd = nums
                break
    if mjd is None:
        raise RuntimeError(f"no MJD header in {path}")
    out = {}
    for x in block:
        lab = x[:4].strip()
        if not lab or not lab[0].isalpha() or lab.startswith("MJD") or '(' not in x[:26]:
            continue
        vals = []
        ok = True
        for i in range(len(mjd)):
            raw = x[26 + 9 * i:35 + 9 * i].strip()
            try:
                vals.append(float(raw))
            except ValueError:
                if partial:
                    vals.append(np.nan)
                    continue
                ok = False
                break
        if ok and np.isfinite(vals).any():
            out.setdefault(lab, []).append((mjd, np.asarray(vals)))
    return out


def parse(path: Path):
    rows = defaultdict(dict)
    with gzip.open(path, "rt", errors="replace") as f:
        for line in f:
            if not line.startswith("AR "):
                continue
            q = line.split()
            if len(q) < 10 or q[1] == "GPST":
                continue
            year, month, day, hour, minute = map(int, q[2:7])
            second = int(round(float(q[7])))
            key = (year, month, day, hour, minute, second)
            rows[q[1]][key] = float(q[9])
    return rows


def build_combinatorial(t_keep, mask_deg=10.0):
    sats = read_tle(DATA / "iridium.tle")
    n_sat = len(sats)
    ground = np.array([geodetic_to_ecef(la, lo, h)
                       for _, la, lo, h in GROUND])
    air = np.array([geodetic_to_ecef(la, lo, h + 10000.0)
                    for name, la, lo, h in GROUND if name in AIR])
    n_g, n_a = len(ground), len(air)
    n = n_sat + n_g + n_a
    start = datetime(2026, 12, 2, 0, 0, 0)
    up = np.vstack([ground / np.linalg.norm(ground, axis=1, keepdims=True),
                    air / np.linalg.norm(air, axis=1, keepdims=True)])

    laps, lams, vecs = [], [], []
    for t in t_keep:
        now = start + timedelta(seconds=int(t) * 60)
        jd, fr = jday(now.year, now.month, now.day, now.hour,
                          now.minute, now.second)
        pos = np.zeros((n_sat, 3))
        for k, sat in enumerate(sats):
            err, r, _ = sat.sgp4(jd, fr)
            assert err == 0
            pos[k] = teme_to_ecef(r, jd, fr)
        allpos = np.vstack([pos, ground, air])

        A = np.zeros((n, n))
        for k in range(n_sat):
            if np.isnan(pos[k]).any():
                continue
            if k + 1 < n_sat:
                dist = np.linalg.norm(pos[k + 1:] - pos[k], axis=1)
                near = np.where(dist <= 5000.0)[0] + k + 1
                for j in near:
                    w = math.exp(-(np.linalg.norm(allpos[j] - pos[k]) / 5000.0) ** 2)
                    A[k, j] = A[j, k] = w
        for k in range(n_sat):
            if np.isnan(pos[k]).any():
                continue
            for j in range(n_sat, n):
                # Line of sight points from the node to the satellite, so that
                # its scalar product with the local up direction is sin(elevation).
                vec = pos[k] - allpos[j]
                dist = np.linalg.norm(vec)
                if dist > 3000.0 or dist == 0.0:
                    continue
                sin_el = float(np.dot(vec / dist, up[j - n_sat]))
                if sin_el < math.sin(math.radians(mask_deg)):
                    continue
                w = math.exp(-(dist / 3000.0) ** 2)
                A[k, j] = A[j, k] = w
        for j in range(n_sat, n_sat + n_g):
            for l in range(n_sat + n_g, n):
                if GROUND[j - n_sat][0] != AIR[l - n_sat - n_g]:
                    continue
                A[j, l] = A[l, j] = 1.0
        n_comp,_=connected_components(csr_matrix(A>0),directed=False)
        PRECOMP.append(int(n_comp))
        PREEDGES.append(int((A>0).sum()//2))
        if t%10==0:
            assert n_comp==1
            laps.append(np.diag(A.sum(axis=1))-A)
    return np.stack(laps)
