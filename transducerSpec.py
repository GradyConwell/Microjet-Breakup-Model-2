# Grady Conwell, 2026
#
# Hardware requirements for a design from design.py: the pair of airborne transducers that make the moving standing
# wave, and the nozzle actuator that perturbs the jet: a piezo with the capillary nozzle glued to its side, shaking
# it along its axis. Everything is derived from the calibrated stream (design.csv) and
# the operating intensity read off the sweep, so a new design or operating point re-derives the whole spec.
#
#   .venv/bin/python transducerSpec.py [sweeps/design_125um_17.5kHz] [--intensity 0.6 --rated 1.0 --distance 5 ...]
#
# Intensities are the sweep's: W/cm² at each transducer face with 5 mm of air to the jet (transducerSettings.ipynb).
# The physical requirement is the pressure at the jet, so --distance changes only the face values.

import argparse
import csv
import math
from pathlib import Path

import sweep

RHO_AIR, C_AIR, BETA_AIR = sweep.AIR_DENSITY, sweep.AIR_SOUND_SPEED, 1.2  # kg/m^3, m/s, nonlinearity coefficient
LIQUID_SOUND_SPEED = 1680.0  # m/s, 40% w/w glycerol-water (acousticForcing.hpp)


def read(path):
    with open(path) as f: return {r["quantity"]: float(r["value"]) for r in csv.DictReader(f) if r["value"]}


def soundSpeed(celsius): return 331.3 * math.sqrt(1 + celsius / 273.15)
def attenuation(frequency): return sweep.ATTENUATION_AT_1MHZ * (frequency / 1e6) ** 2  # dB/cm
def spl(amplitude): return 20 * math.log10(amplitude / math.sqrt(2) / 20e-6)


def besselJ1(x):  # series, ample for x < 3
    return sum((-1) ** m * (x / 2) ** (2 * m + 1) / (math.factorial(m) * math.factorial(m + 1)) for m in range(20))


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("design", nargs="?", default="sweeps/design_125um_17.5kHz")
    cli.add_argument("--intensity", type=float, default=0.6, help="W/cm², nominal operating point (sweep units)")
    cli.add_argument("--rated", type=float, default=1.0, help="W/cm², continuous rating the transducers must have")
    cli.add_argument("--distance", type=float, default=5.0, help="mm of air from each face to the jet")
    cli.add_argument("--aperture", type=float, default=10.0, help="mm, outer diameter of the radiating face")
    cli.add_argument("--bore", type=float, default=0.0, help="mm, central hole of an annular face (0: solid)")
    cli.add_argument("--efficiency", type=float, default=0.05, help="electro-acoustic efficiency, for power budgets")
    cli.add_argument("--orifice-length", type=float, help="µm (default: the orifice diameter)")
    cli.add_argument("--tube-id", type=float, default=0.5, help="mm, capillary bore behind the orifice")
    cli.add_argument("--tube-od", type=float, default=1.0, help="mm, capillary outer diameter")
    cli.add_argument("--column", type=float, default=10.0,
                     help="mm of liquid that moves with the capillary: orifice to the first soft (pressure-release) feed")
    cli.add_argument("--overhang", type=float, default=3.0, help="mm of capillary beyond the glue joint")
    cli.add_argument("--tube-modulus", type=float, default=70.0, help="GPa (70: fused silica / glass)")
    cli.add_argument("--tube-density", type=float, default=2200.0, help="kg/m^3")
    args = cli.parse_args()

    d, p = read(Path(args.design) / "design.csv"), read(Path(args.design) / "calibration" / "parameters.csv")
    rate, vDrop, spacing = d["forcing_kHz"] * 1e3, d["drop_velocity_ms"], d["drop_spacing_um"] * 1e-6
    nodeSpacing = spacing / d["pressureNodesPerDropletSpacing"]

    # ---- Airborne pair -------------------------------------------------------------------------------------------
    fUp, fDown = (C_AIR + vDrop) / (2 * nodeSpacing), (C_AIR - vDrop) / (2 * nodeSpacing)
    fMean = (fUp + fDown) / 2
    wavelength = C_AIR / fMean
    # retuning: node spacing must equal the real drop spacing (v / rate) at the real sound speed
    cLow, cHigh, vLow, vHigh = soundSpeed(15), soundSpeed(25), 0.95 * vDrop, 1.05 * vDrop
    bandLow = rate * (cLow / vHigh - 1) / 2 / d["pressureNodesPerDropletSpacing"]
    bandHigh = rate * (cHigh / vLow + 1) / 2 / d["pressureNodesPerDropletSpacing"]
    perUnit = sweep.transducerIntensity({"acoustic_pressure": 1.0, "acoustic_frequency": fMean * 1e-6})

    def field(intensity):  # sweep intensity -> per-transducer amplitude at the jet and at the face (this geometry)
        atJet = math.sqrt(intensity / perUnit) / 2  # each travelling wave carries half the antinode amplitude
        atFace = atJet * 10 ** (attenuation(fMean) * args.distance / 10 / 20)
        return atJet, atFace, atFace ** 2 / (2 * RHO_AIR * C_AIR) * 1e-4

    area = math.pi / 4 * (args.aperture ** 2 - args.bore ** 2) * 1e-2  # cm²
    radius = args.aperture / 2 * 1e-3
    nearField = radius ** 2 / wavelength
    z = args.distance * 1e-3
    ripple = wavelength / (1 - z / math.hypot(z, radius))  # local period of on-axis maxima of a plane piston

    print(f"AIRBORNE PAIR  (moving standing wave, {d['pressureNodesPerDropletSpacing']:.0f} node per drop spacing)")
    print(f"  node spacing           {nodeSpacing * 1e6:8.1f} um   (= drop spacing; drops at {vDrop:.3f} m/s)")
    print(f"  upstream (+z) drive    {fUp * 1e-3:8.2f} kHz")
    print(f"  downstream (-z) drive  {fDown * 1e-3:8.2f} kHz")
    print(f"  difference             {(fUp - fDown) * 1e-3:8.2f} kHz   (= nozzle frequency: lock to the nozzle clock)")
    print(f"  retuning band          {bandLow * 1e-3:6.0f}-{bandHigh * 1e-3:.0f} kHz  (drop velocity +-5%, air 15-25 C)"
          f" -> -3 dB bandwidth >= {100 * (bandHigh - bandLow) / fMean:.0f}% of {fMean * 1e-3:.0f} kHz")
    print(f"  wavelength             {wavelength * 1e6:8.1f} um   attenuation {attenuation(fMean):.2f} dB/cm")
    for label, intensity in (("nominal", args.intensity), ("rated", args.rated)):
        atJet, atFace, faceIntensity = field(intensity)
        shock = RHO_AIR * C_AIR ** 3 / (BETA_AIR * 2 * math.pi * fMean * atFace)
        sigma = z / shock
        kept = 2 * besselJ1(sigma) / sigma if sigma < 1 else float("nan")
        print(f"  {label:7s} ({intensity:.2f} W/cm² sweep units)")
        print(f"    at the jet           {atJet:8.0f} Pa 0-pk per transducer ({spl(atJet):.1f} dB SPL), "
              f"antinode {2 * atJet:.0f} Pa")
        print(f"    at the face          {atFace:8.0f} Pa 0-pk ({spl(atFace):.1f} dB SPL), {faceIntensity:.2f} W/cm² CW, "
              f"{faceIntensity * area:.2f} W acoustic, ~{faceIntensity * area / args.efficiency:.0f} W electrical "
              f"at {100 * args.efficiency:.0f}% efficiency")
        print(f"    shock distance       {shock * 1e3:8.1f} mm   path/shock = {sigma:.2f}"
              + (f", fundamental kept {100 * kept:.0f}%" if sigma < 1 else ", SHOCK FORMS before the jet"))
    print(f"  aperture               {args.aperture:.1f} mm OD, {args.bore:.1f} mm bore, {area:.2f} cm²; "
          f"near field {nearField * 1e3:.0f} mm, on-axis ripple period at {args.distance:g} mm ~{ripple * 1e3:.1f} mm")

    # ---- Nozzle actuator: capillary glued to the side of a piezo, driven along its axis ----------------------------
    # The capillary moves axially by X sin(wt). The liquid column inside (length Lc, up to a pressure-release feed)
    # is accelerated with it, which develops rho Lc X w^2 at the orifice. That pressure drives the exit-velocity
    # modulation through the orifice (Bernoulli + viscous + inertia) and the column's own inertia relative to the
    # tube. (The nozzle's own velocity X w also adds to the lab-frame jet velocity; it is reported, and is small.)
    rho, mu, r, U = p["liquid_density"], p["viscosity"] * 1e-3, p["nozzle_radius"] * 1e-6, p["jet_velocity"]
    length = (args.orifice_length or 2 * p["nozzle_radius"]) * 1e-6
    omega = 2 * math.pi * rate
    flow = math.pi * r ** 2 * U
    static = 0.5 * rho * U ** 2 + 8 * mu * length * U / r ** 2
    Ri, Ro, Lc, E = args.tube_id / 2e3, args.tube_od / 2e3, args.column * 1e-3, args.tube_modulus * 1e9
    # model: radius modulation delta at constant flow == exit-velocity modulation ~2 delta in a fixed orifice
    modulations = (0.01, 2 * d["nozzleModulation"])
    resistive = rho * U + 8 * mu * length / r ** 2                                   # Pa per m/s of exit velocity
    inertive = rho * (length + 1.7 * r) * omega + omega * rho * Lc * (r / Ri) ** 2   # orifice + column relative flow
    impedance = math.hypot(resistive, inertive)

    def stroke(eps): return eps * U * impedance / (rho * Lc * omega ** 2)            # m, 0-pk

    # liquid column resonance (closed at the orifice, released at the feed): quarter wave at the Korteweg speed
    K = rho * LIQUID_SOUND_SPEED ** 2
    wallTerm = 2 / E * (Ro ** 2 + Ri ** 2) / (Ro ** 2 - Ri ** 2)
    cColumn = 1 / math.sqrt(rho * (1 / K + wallTerm))
    fColumn = cColumn / (4 * Lc)
    maxColumn = cColumn / (4 * 3 * rate)
    # cantilevered overhang: first bending mode (liquid mass included)
    I = math.pi / 4 * (Ro ** 4 - Ri ** 4)
    massPerLength = args.tube_density * math.pi * (Ro ** 2 - Ri ** 2) + rho * math.pi * Ri ** 2
    bendingStiffness = math.sqrt(E * I / massPerLength)
    def bending(L): return 1.875 ** 2 / (2 * math.pi) * bendingStiffness / L ** 2
    fBend = bending(args.overhang * 1e-3)
    maxOverhang = math.sqrt(1.875 ** 2 / (2 * math.pi) * bendingStiffness / (3 * rate))
    movingMass = massPerLength * (Lc + args.overhang * 1e-3)
    big = stroke(modulations[1])

    print(f"\nNOZZLE ACTUATOR  (capillary glued to the side of a piezo; orifice {2 * r * 1e6:.1f} um, "
          f"{flow * 6e7:.2f} mL/min, static ~{static * 1e-3:.0f} kPa)")
    print(f"  capillary              {args.tube_id:g} mm ID x {args.tube_od:g} mm OD, E = {args.tube_modulus:g} GPa; "
          f"liquid column {args.column:g} mm, overhang {args.overhang:g} mm")
    print(f"  drive                  {rate * 1e-3:8.2f} kHz sine, master clock for the airborne pair; motion ALONG the "
          f"capillary axis")
    for eps in modulations:
        X = stroke(eps)
        print(f"  for +-{100 * eps:2.0f}% exit velocity  {X * 1e9:8.1f} nm 0-pk at the capillary "
              f"({X * omega ** 2 / 9.81:.0f} g; nozzle's own velocity adds {100 * X * omega / U:.2f}%)")
    print(f"  moving mass            {movingMass * 1e6:8.1f} mg (capillary + liquid) -> "
          f"{movingMass * big * omega ** 2:.2f} N 0-pk at +-{100 * modulations[1]:.0f}%")
    print(f"  liquid column          quarter-wave resonance {fColumn * 1e-3:.0f} kHz (wave speed {cColumn:.0f} m/s); "
          f"keep the column <= {maxColumn * 1e3:.1f} mm for >= 3x drive")
    print(f"  overhang bending mode  {fBend * 1e-3:8.0f} kHz; keep the overhang <= {maxOverhang * 1e3:.1f} mm for >= 3x drive")
    print(f"  actuator resonance     > {3 * rate * 1e-3:.0f} kHz with the capillary attached")


if __name__ == "__main__":
    main()
