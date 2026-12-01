from pathlib import Path
import csv
import hashlib
import itertools
import json
import sys
import time
import numpy as np
import argparse

C = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(C))
from src.rock_physics.blake import (
    blake_prior_acoustic_properties,
    BLAKE_SOFT_MUD_CONSTANTS,
)
from src.rock_physics.gassmann import saturation_to_acoustic_properties


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def writecsv(output, name, rows):
    with (output / name).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def frozen(phi, h, g, s=1, a=0.95):
    v, r = blake_prior_acoustic_properties(
        np.asarray(phi),
        np.asarray(h),
        np.asarray(g),
        np.zeros(np.broadcast(phi, h, g).shape, dtype=bool),
        hydrate_response_scale=s,
        gas_patchiness=a,
    )
    return np.asarray(v), np.asarray(r)


def variant(phi, h, g, critical=0.75, n=3.2, patch=0.95, s=1, a=0.95):
    phi, h, g = [np.array([x], dtype=float) for x in [phi, h, g]]
    water = np.zeros(1, dtype=bool)
    kw = dict(BLAKE_SOFT_MUD_CONSTANTS)
    kw.update(critical_phi=critical, frame_exponent=n)
    z = np.zeros(1)
    b, _ = saturation_to_acoustic_properties(phi, z, z, water, **kw)
    vhr, rhr = saturation_to_acoustic_properties(phi, h, z, water, **kw)
    v, r = saturation_to_acoustic_properties(phi, h, g, water, **kw)
    vg, rg = saturation_to_acoustic_properties(
        phi, h, (patch * (1 - h)).astype(np.float32), water, **kw
    )
    fg = np.clip(g / (1 - h), 0, 0.95)
    mh = 1 / (
        (1 - fg) / (rhr.astype(float) * vhr.astype(float) ** 2)
        + fg / (rg.astype(float) * vg.astype(float) ** 2)
    )
    mix = (1 - a) * r.astype(float) * v.astype(float) ** 2 + a * mh
    return float((np.sqrt(mix / r) + (s - 1) * (vhr.astype(float) - b))[0]), float(r[0])


def main():
    parser = argparse.ArgumentParser(
        description="Check monotonicity and single-parameter sensitivity of the archived property mapping"
    )
    parser.add_argument(
        "--output", type=Path, default=C / "outputs/property_sensitivity"
    )
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    start = time.time()
    curves = []
    checks = []
    states = []
    nominal_error = []
    stress = []
    for phi, s, a in itertools.product(
        [0.38, 0.5, 0.6, 0.7], [0.82, 1, 1.12], [0.9, 0.95, 1]
    ):
        for kind, fixed in [
            ("hydrate", 0),
            ("hydrate", 0.02),
            ("gas", 0),
            ("gas", 0.1),
        ]:
            x = (
                np.linspace(0, 0.22, 111)
                if kind == "hydrate"
                else np.linspace(0, 0.065, 131)
            )
            h = x if kind == "hydrate" else np.full_like(x, fixed)
            g = np.full_like(x, fixed) if kind == "hydrate" else x
            v, r = frozen(np.full_like(x, phi), h, g, s, a)
            ai = v.astype(float) * r / 1e6
            for prop, y, tol in [
                ("Vp", v, 0.001),
                ("rho", r, 0.001),
                ("AI", ai, 0.00001),
            ]:
                delta = np.diff(y.astype(float))
                expected = 1 if kind == "hydrate" else -1
                # Density can decrease with hydrate because hydrate replaces denser water; no imposed hydrate-density sign.
                checks.append(
                    dict(
                        phi=phi,
                        s=s,
                        alpha=a,
                        curve=kind,
                        fixed_other_saturation=fixed,
                        property=prop,
                        min_value=float(y.min()),
                        max_value=float(y.max()),
                        negative_steps=int((delta < -tol).sum()),
                        positive_steps=int((delta > tol).sum()),
                        largest_step=float(np.abs(delta).max()),
                        finite_positive=bool(np.isfinite(y).all() and (y > 0).all()),
                    )
                )
            for i in range(len(x)):
                curves.append(
                    dict(
                        phi=phi,
                        s=s,
                        alpha=a,
                        curve=kind,
                        fixed_other_saturation=fixed,
                        Sh=float(h[i]),
                        Sg=float(g[i]),
                        Vp=float(v[i]),
                        rho=float(r[i]),
                        AI_MRayl=float(ai[i]),
                    )
                )
    for phi, h, g in itertools.product(
        [0.38, 0.5, 0.6, 0.7], [0, 0.1, 0.22], [0, 0.02, 0.065]
    ):
        if h + g > 0.25:
            continue
        v, r = variant(phi, h, g)
        vf, rf = frozen(np.array([phi]), np.array([h]), np.array([g]))
        nominal_error.append(abs(v - float(vf[0])))
        states.append(dict(phi=phi, Sh=h, Sg=g, Vp=v, rho=r))
        for name, values in [
            ("critical", [0.7, 0.75, 0.8]),
            ("n", [2.8, 3.2, 3.6]),
            ("patch", [0.9, 0.95, 1]),
            ("s", [0.82, 1, 1.12]),
            ("a", [0, 0.9, 0.95, 1]),
        ]:
            for value in values:
                vv, rr = variant(phi, h, g, **{name: value})
                stress.append(
                    dict(
                        phi=phi,
                        Sh=h,
                        Sg=g,
                        parameter=name,
                        value=value,
                        reference_Vp=v,
                        Vp=vv,
                        delta_Vp=vv - v,
                        reference_AI=v * r / 1e6,
                        AI=vv * rr / 1e6,
                        delta_AI=(vv * rr - v * r) / 1e6,
                    )
                )
    assert max(nominal_error) < 0.001
    assert all(c["finite_positive"] for c in checks)
    writecsv(output, "SATURATION_CURVES.csv", curves)
    writecsv(output, "CURVE_CHECKS.csv", checks)
    writecsv(output, "PARAMETER_STRESS.csv", stress)
    summary = {
        "nominal_wrapper_max_error_m_s": max(nominal_error),
        "curves": len(checks) // 3,
        "curve_points": len(curves),
        "states": len(states),
        "stress_rows": len(stress),
        "all_curve_fields_finite_positive": True,
        "parameter_max_absolute_effect": {
            name: {
                "Vp_m_s": max(
                    abs(r["delta_Vp"]) for r in stress if r["parameter"] == name
                ),
                "AI_MRayl": max(
                    abs(r["delta_AI"]) for r in stress if r["parameter"] == name
                ),
            }
            for name in ["critical", "n", "patch", "s", "a"]
        },
        "hydrate_Vp_curves_with_decreasing_steps": sum(
            r["negative_steps"] > 0
            for r in checks
            if r["curve"] == "hydrate" and r["property"] == "Vp"
        ),
        "gas_Vp_curves_with_increasing_steps": sum(
            r["positive_steps"] > 0
            for r in checks
            if r["curve"] == "gas" and r["property"] == "Vp"
        ),
        "elapsed_s": time.time() - start,
        "python": sys.version,
        "numpy": np.__version__,
        "source_sha256": {
            str(f.relative_to(C)): sha(f)
            for f in [
                C / "src/rock_physics/blake.py",
                C / "src/rock_physics/gassmann.py",
            ]
        },
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
