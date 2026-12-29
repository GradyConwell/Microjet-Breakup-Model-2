// Grady Conwell, 2026
//
// Rayleigh breakup of a 18.5 µm microjet, after Van Hoeve et al. (2010), "Breakup of diminutive Rayleigh jets",
// using the slender-jet (lubrication) equations of Eggers & Dupont, J. Fluid Mech. 262, 205 (1994).
//
// Lengths are in h0, time in the capillary time tc = sqrt(rho h0^3 / gamma), velocities in uc = h0 / tc.
// The jet is written in terms of a = h^2, which keeps the equations regular at a rounded tip (h -> 0):
//   a_t + (a v)' = 0
//   (a v)_t + (a v^2)' = G' + 3 Oh (a v')'
//
// G is the axial surface-tension force on a cross-section (divided by pi gamma h0), so both equations conserve mass and
// momentum exactly.
//
// The N cells span the jet evenly from the nozzle (z = 0) to the tip (z = L), so z = xi L(t). Cell centres hold a,
// cell faces hold v (staggered: face 0 is the nozzle, face N the tip), and the tip moves with the fluid: dL/dt = v_N.
// Pinch-off: when the neck radius drops below 100 nm, the part downstream becomes a drop and the remaining jet is
// redistributed over the N cells. Detached drops are carried as (volume, momentum). Objects that touch
// (gap < 0.005 h0) while approaching coalesce. A drop caught by the jet tip is absorbed into the tip cells.
//
// SYMBOLS referenced in equations and comments (all dimensionless)
//   a, h       Squared radius h^2 and radius of the jet; a(-1) and a(N) are ghost cells for the nozzle and the tip
//   v          Axial velocity at a face
//   L, dz      Jet length (nozzle to tip) and cell width L / N
//   '          Derivative along z
//   Oh         Ohnesorge number mu / sqrt(rho gamma h0): viscosity vs. inertia and surface tension (~0.10)
//   U          Jet velocity at the nozzle, vjet / uc = sqrt(We) (~2.95)
//   G, S       Capillary tension h^2 K and viscous tension a v' on a cross-section
//
// OUTPUT  results/<YYYYMMDD_HHMMSS>/
//   jet.csv       t, L and h at every cell centre, one row per 1 µs frame
//   drops.csv     t, z, R, v of every drop in flight, per frame
//   events.csv    every pinch-off and absorption
//   neck.csv      minimum neck radius after every integrator step (for the Fig. 6 power law)
//   acoustic.txt  the acoustic wave used for the run
//   parameters.csv  model and acoustic inputs as quantity,value,unit (read by plotJetProfile.py)
//
// REMOTE CONTROL  Any input declared with parameter("name", default) can be set without recompiling through the
// environment variable MICROJET_<name>, e.g.  MICROJET_jetVelocity=5.6 MICROJET_pressureAmplitude=3000 ./microjet
// MICROJET_runDirectory=<path> writes the output there instead of results/<timestamp>. See sweep.py.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <format> // and let there be python style text formatting.
#include <fstream>
#include <iostream>
#include <numbers>
#include <random>
#include <set>
#include <vector>
#include <heyoka/heyoka.hpp> // ODE library

#include "acousticForcing.hpp"

#ifdef _WIN32
#define environ _environ // <cstdlib>
#else
extern char** environ; // POSIX: the process environment
#endif

using namespace std;
using namespace heyoka;
constexpr double PI = numbers::pi;

// REMOTE CONTROL ======================================================================================================
// Inputs are read here, during static initialisation, so every derived scale below follows an override automatically.
set<string>& remoteControlNames() { static set<string> names; return names; }

const char* remoteControlOverride(const string& name) {
    remoteControlNames().insert(name);
    return getenv(("MICROJET_" + name).c_str());
}

double parameter(const string& name, double defaultValue) {
    const char* text = remoteControlOverride(name);
    if (!text) return defaultValue;
    char* end = nullptr;
    const double value = strtod(text, &end);
    if (end == text || *end != '\0') {
        cerr << "MICROJET_" << name << "=" << text << " is not a number\n";
        exit(1);
    }
    return value;
}

string parameter(const string& name, const char* defaultValue) {
    const char* text = remoteControlOverride(name);
    return text ? text : defaultValue;
}

// Echoes every MICROJET_* override; stops on one that names no input (a typo would otherwise be ignored silently).
void reportRemoteControl() {
    for (char** entry = environ; *entry; entry++) {
        const string variable = *entry;
        if (!variable.starts_with("MICROJET_")) continue;
        const string name = variable.substr(9, variable.find('=') - 9);
        if (!remoteControlNames().contains(name)) {
            cerr << "Unknown remote-control input MICROJET_" << name << "\n";
            exit(1);
        }
        cout << "Remote control: " << variable.substr(9) << "\n";
    }
}
// =====================================================================================================================

// Physical inputs (SI) defaults for: 40% w/w glycerol-saline microjet, Van Hoeve et al. (2010) Sec. III.A
//const double liquidDensity = 1098.0;   // kg/m^3
//const double surfaceTension = 0.0679;  // N/m
//const double viscosity = 3.65e-3;      // Pa s
//const double jetRadius = 18.5e-6;      // m, unperturbed radius h0: the length scale
//const double jetVelocity = 5.4;        // m/s, at the nozzle
//const double nozzleModulation = 0.005; // amplitude of the nozzle radius modulation, as a fraction of h0 (paper: 0.005)

const double liquidDensity = parameter("liquidDensity", 1098.0);      // kg/m^3
const double surfaceTension = parameter("surfaceTension", 0.0679);    // N/m
const double viscosity = parameter("viscosity", 3.65e-3);             // Pa s
const double jetRadius = parameter("jetRadius", 18.5e-6);             // m, unperturbed radius h0: the length scale
const double jetVelocity = parameter("jetVelocity", 5.4);             // m/s, at the nozzle
const double nozzleModulation = parameter("nozzleModulation", 0.005); // nozzle radius modulation / h0 (paper: 0.005)

// FLOW-RATE NOISE =====================================================================================================
// The supply never delivers a perfectly steady flow. The nozzle flow rate is Q0 (1 + n(t)), with n(t) white pressure
// noise filtered by the hydraulic RC of the feed line: a first-order low-pass spectrum S(f) ~ 1 / (1 + (f / fc)^2).
// n(t) is synthesised as a sum of sinusoids with random (log-uniform) frequencies in [fMin, fMax] and random phases,
// weighted to follow S(f), then scaled so that max |n| over the run is exactly flowRateNoise. Being smooth, it can sit
// inside the Taylor integrator as an analytic function of t. flowRateNoise = 0 gives the noise-free model.
const double flowRateNoise = parameter("flowRateNoise", 0.01);                          // in %, peak |dQ / Q0|
const int flowRateNoiseSeed = int(parameter("flowRateNoiseSeed", 1));                   // same realisation
const double flowRateNoiseCorner = parameter("flowRateNoiseCorner", 20e3);              // Hz, fc of the feed line
const double flowRateNoiseMinFrequency = parameter("flowRateNoiseMinFrequency", 1e3);   // Hz, ~1 / run time
const double flowRateNoiseMaxFrequency = parameter("flowRateNoiseMaxFrequency", 100e3); // Hz, beyond Rayleigh cut-off
constexpr int flowRateNoiseModeCount = 32;
// =====================================================================================================================

// STARTING RIPPLE =====================================================================================================
// An unforced jet breaks up because it leaves the nozzle with a tiny surface ripple that grows. startingRipple is the
// size of that ripple: the rms radius disturbance at the nozzle, in metres, counting only the part that grows, spread
// evenly over the unstable wavenumbers. It is added on top of the nozzle modulation and the flow-rate noise, so set
// nozzleModulation and flowRateNoise to 0 for an unforced jet. startingRipple = 0 (default) is the original model.
//
// Setting it: measure the mean breakup length Lb of the unforced jet on the real nozzle, then
//   startingRipple = h0 exp(-Lb / (vjet tc (sqrt(8) + 6 Oh)))
// (fastest linear growth from the nozzle to pinch-off). Lb depends on its logarithm, so this is good to a factor, not
// to a percent. The thermal estimate printed at start-up, sqrt(kB T / (2 sqrt(2) pi^2 gamma)) ~ 0.05 nm, is the start
// inside the breakup-length law of Kooij et al. (arXiv:2412.15974): a floor for a quiet, smooth nozzle, not a
// prediction for a given nozzle. Use jets with rho h0 vjet^2 / gamma above ~16: slower water jets break up early by
// themselves, as the recoiling tip disturbs the jet behind it, so their Lb says little about the ripple.
const double startingRipple = parameter("startingRipple", 0.0);           // m, rms; 0 = off
const int startingRippleSeed = int(parameter("startingRippleSeed", 1));   // same realisation
constexpr int startingRippleModeCount = 60;
// =====================================================================================================================

// Scales and dimensionless groups
const double capillaryTime = sqrt(liquidDensity * jetRadius * jetRadius * jetRadius / surfaceTension); // s, ~10 µs
const double velocityScale = jetRadius / capillaryTime;                                // m/s
const double ohnesorgeNumber = viscosity / sqrt(liquidDensity * surfaceTension * jetRadius);
const double meanNozzleVelocity = jetVelocity / velocityScale; // U = sqrt(We)
// 2 pi f with f = vjet / lambda_opt and lambda_opt = 2 sqrt(2) pi h0, the fastest-growing Rayleigh wavelength
const double forcingAngularFrequency = meanNozzleVelocity / sqrt(2.0);

// Numerical settings
const int cellCount = 500;                  // cells from nozzle to tip, as in the paper
const double pinchRadius = 100e-9 / jetRadius; // neck radius at which the jet pinches off, 100 nm
const double coalescenceGap = 0.005;         // gap below which approaching objects coalesce
// FRONT VISCOSITY: where fast liquid runs into the slow bulb at the tip, the velocity drops across a front about 3 Oh
// wide (in units of h0 over the velocity jump). In water that is thinner than a cell; the centred scheme then rings from
// cell to cell until one cell is driven to zero. The von Neumann-Richtmyer remedy spreads the front over a few cells: an
// extra viscous tension that grows with the velocity drop per cell. It acts only under strong compression, is a tension
// like the others (so mass and momentum are untouched), and fades as the grid is refined. 0 = off, the original scheme.
const double frontViscosity = parameter("frontViscosity", 1.0);
constexpr double frontVelocityDrop = 1.0;    // velocity drop per cell (uc) above which it takes hold
const double frameInterval = 1e-6 / capillaryTime; // 1 µs between output frames
double endTime = parameter("endTime_us", 400.0) * 1e-6 / capillaryTime; // or ./microjet <end time in µs>

// Conversion of model units to output units
const double toMicrometres = jetRadius * 1e6, toMicroseconds = capillaryTime * 1e6, toMetresPerSecond = velocityScale;

// State vector
// a at the cell centres 0 .. N-1, then v at the faces 1 .. N (face N is the tip; face 0, the nozzle, is not stored),
// then the jet length L.
constexpr int stateSize = 2 * cellCount + 1;
constexpr int squaredRadiusIndex(int cell) { return cell; }
constexpr int faceVelocityIndex(int face) { return cellCount + face - 1; }
constexpr int jetLengthIndex = 2 * cellCount;

// Named access to the integrator's numerical state.
struct JetState {
    double* values;
    double& squaredRadius(int cell) const { return values[squaredRadiusIndex(cell)]; }
    double& faceVelocity(int face) const { return values[faceVelocityIndex(face)]; }
    double& length() const { return values[jetLengthIndex]; }
    double tipVelocity() const { return faceVelocity(cellCount); }
    double cellWidth() const { return length() / cellCount; }
};

// A detached drop: volume, momentum (volume * velocity) and centre of mass `position` at `time`.
struct Drop {
    double volume, momentum, position, time;
    double freeUntil = 0.0; // the tip cannot catch the drop before this time, unless the two have parted since pinch-off
    double velocity() const { return momentum / volume; }
    double radius() const { return cbrt(3.0 * volume / (4.0 * PI)); }
    double rearEdge() const { return position - radius(); }
    double frontEdge() const { return position + radius(); }
};

// Nozzle: h = 1 + delta sin(omega t) with a constant flow rate, so v = U / h^2 (paper, Eqs. 8-9).
// Templated so the integrator (heyoka expressions) and the grid remapping (doubles) share one definition.
template <class Time>
Time nozzleSquaredRadius(const Time& time) {
    auto nozzleRadius = 1.0 + nozzleModulation * sin(forcingAngularFrequency * time);
    return nozzleRadius * nozzleRadius;
}

// FLOW-RATE NOISE: n(t) = sum of amplitude sin(angularFrequency t + phase), in model units. Set in main().
struct NoiseMode { double amplitude, angularFrequency, phase; };
vector<NoiseMode> flowRateNoiseModes;

vector<NoiseMode> synthesiseFlowRateNoise(double duration) {
    if (flowRateNoise <= 0.0) return {};
    mt19937_64 generator(flowRateNoiseSeed);
    uniform_real_distribution<double> unit(0.0, 1.0);
    vector<NoiseMode> modes(flowRateNoiseModeCount);
    for (NoiseMode& mode : modes) {
        // log-uniform frequencies sample df ~ f, so amplitude^2 ~ S(f) f keeps the spectrum S(f)
        const double f = flowRateNoiseMinFrequency * pow(flowRateNoiseMaxFrequency / flowRateNoiseMinFrequency, unit(generator));
        mode = {sqrt(f / (1.0 + pow(f / flowRateNoiseCorner, 2))), 2.0 * PI * f * capillaryTime, 2.0 * PI * unit(generator)};
    }
    double peak = 0.0; // max |n| over the run, sampled 20 times per period of the fastest mode
    const double sampleStep = 0.05 / (flowRateNoiseMaxFrequency * capillaryTime);
    for (double t = 0.0; t <= duration; t += sampleStep) {
        double n = 0.0;
        for (const NoiseMode& mode : modes) n += mode.amplitude * sin(mode.angularFrequency * t + mode.phase);
        peak = max(peak, abs(n));
    }
    for (NoiseMode& mode : modes) mode.amplitude *= flowRateNoise / peak;
    return modes;
}

// STARTING RIPPLE: extra modes of n(t) whose growing part has an rms radius amplitude of startingRipple.
// A velocity disturbance U n at fixed nozzle radius splits into a growing and a decaying ripple of equal size. With the
// growth rates W+- of W^2 + 3 Oh k^2 W = k^2 (1 - k^2) / 2, the growing one has radius amplitude A = n k U / (2 (W+ - W-)).
vector<NoiseMode> synthesiseStartingRipple() {
    if (startingRipple <= 0.0) return {};
    mt19937_64 generator(startingRippleSeed);
    uniform_real_distribution<double> unit(0.0, 1.0);
    vector<NoiseMode> modes(startingRippleModeCount);
    const double kMin = 0.2, kMax = 1.0; // unstable wavenumbers, times h0 (longer waves barely grow)
    const double amplitude = startingRipple / jetRadius * sqrt(2.0 / startingRippleModeCount); // radius, each mode
    for (int i = 0; i < startingRippleModeCount; i++) { // one random wavenumber in each of equal bands
        const double k = kMin + (kMax - kMin) * (i + unit(generator)) / startingRippleModeCount;
        const double growthRateGap = k * sqrt(2.0 * (1.0 - k * k) + pow(3.0 * ohnesorgeNumber * k, 2)); // W+ - W-
        modes[i] = {2.0 * amplitude * growthRateGap / (k * meanNozzleVelocity), k * meanNozzleVelocity, 2.0 * PI * unit(generator)};
    }
    return modes;
}

// Nozzle velocity: flow rate U (1 + n(t)) through the nozzle area h^2.
template <class Time>
Time nozzleVelocity(const Time& time) {
    Time relativeFlowRate(1.0);
    for (const NoiseMode& mode : flowRateNoiseModes)
        relativeFlowRate = relativeFlowRate + mode.amplitude * sin(mode.angularFrequency * time + mode.phase);
    return meanNozzleVelocity * relativeFlowRate / nozzleSquaredRadius(time);
}

// Slender-jet equations
// Capillary tension G = h^2 K = a^2 (1 + a''/2) / (a + a'^2/4)^(3/2) at a cell, from a at the cell and its neighbours.
expression capillaryTension(const expression& aBehind, const expression& aHere, const expression& aAhead,
                            const expression& dz) {
    auto slope = (aAhead - aBehind) / (2.0 * dz);                     // a'
    auto secondDerivative = (aAhead - 2.0 * aHere + aBehind) / (dz * dz); // a''
    auto curvatureDenominator = aHere + 0.25 * slope * slope;
    return aHere * aHere * (1.0 + 0.5 * secondDerivative) / (curvatureDenominator * sqrt(curvatureDenominator));
}

taylor_adaptive<double> buildJetIntegrator(vector<double> initialState, const AcousticWave& acousticWave) {
    vector<expression> x(stateSize);
    for (int i = 0; i < stateSize; i++) x[i] = make_vars("x" + to_string(i));

    const auto nozzleA = nozzleSquaredRadius(heyoka::time);
    const auto nozzleV = nozzleVelocity(heyoka::time);
    const auto length = x[jetLengthIndex], tipVelocity = x[faceVelocityIndex(cellCount)];
    const auto dz = length / double(cellCount);
    // Ghost cells pin a = a_nozzle at z = 0 and a = 0 at the tip
    auto a = [&](int cell) {
        return cell < 0 ? 2.0 * nozzleA - x[0] : cell >= cellCount ? -x[cellCount - 1] : x[squaredRadiusIndex(cell)];
    };
    auto v = [&](int face) { return face == 0 ? nozzleV : x[faceVelocityIndex(face)]; };
    auto gridVelocity = [&](int face) { return (double(face) / cellCount) * tipVelocity; }; // grid stretches with L
    auto facePosition = [&](int face) { return (double(face) / cellCount) * length; };

    vector<expression> capillary(cellCount), viscous(cellCount), massFlux(cellCount + 1);
    for (int cell = 0; cell < cellCount; cell++) {
        capillary[cell] = capillaryTension(a(cell - 1), a(cell), a(cell + 1), dz);
        viscous[cell] = a(cell) * (v(cell + 1) - v(cell)) / dz; // viscous tension / 3 Oh
        if (frontViscosity > 0.0) { // FRONT VISCOSITY: 3 Oh -> 3 Oh + C dz drop, for drop >> frontVelocityDrop
            auto drop = v(cell) - v(cell + 1);
            auto size = sqrt(drop * drop + frontVelocityDrop * frontVelocityDrop);
            auto smoothDrop = 0.5 * drop * drop * (1.0 + drop / size) / size; // -> drop if > 0, -> 0 if < 0, no linear part
            viscous[cell] = viscous[cell] * (1.0 + frontViscosity / (3.0 * ohnesorgeNumber) * dz * smoothDrop);
        }
    }
    massFlux[0] = nozzleA * nozzleV;          // inflow
    massFlux[cellCount] = expression(0.0);    // the tip moves with the fluid
    for (int face = 1; face < cellCount; face++) // relative to the moving grid
        massFlux[face] = 0.5 * (a(face - 1) + a(face)) * (v(face) - gridVelocity(face));

    // Acceleration of the liquid at each face: capillary + viscous force per unit mass, minus advection
    vector<expression> faceAcceleration(cellCount + 1);
    for (int face = 1; face < cellCount; face++) {
        auto advection = (v(face) - gridVelocity(face)) * (v(face + 1) - v(face - 1)) / (2.0 * dz);
        auto force = (capillary[face] - capillary[face - 1] + 3.0 * ohnesorgeNumber * (viscous[face] - viscous[face - 1])) / (0.5 * (a(face - 1) + a(face)) * dz);
        faceAcceleration[face] = force - advection;
    }
    // Tip: the last half cell is pulled back by the tension of its neighbour (zero area, zero force at the tip)
    faceAcceleration[cellCount] = -(capillary[cellCount - 1] + 3.0 * ohnesorgeNumber * viscous[cellCount - 1]) / (0.5 * a(cellCount - 1) * dz);

    // Acoustic Forcing: radiation pressure on the jet (droplet formation) ================================
    if (acousticWave.actsOnJet)
        for (int face = 1; face <= cellCount; face++)
            faceAcceleration[face] = faceAcceleration[face]
                                   + acousticAccelerationOnJet(acousticWave, facePosition(face), heyoka::time);
    // ==========================================================================================================

    vector<pair<expression, expression>> odes;
    for (int cell = 0; cell < cellCount; cell++) { // mass from net inflow, minus dilution as the grid stretches with L
        auto stretching = a(cell) * tipVelocity / length;
        odes.push_back({x[squaredRadiusIndex(cell)], -(massFlux[cell + 1] - massFlux[cell]) / dz - stretching});
    }
    for (int face = 1; face <= cellCount; face++) odes.push_back({x[faceVelocityIndex(face)], faceAcceleration[face]});
    odes.push_back({length, tipVelocity});

    // Terminal events stop the integrator exactly when a cell reaches the pinch-off radius
    vector<taylor_adaptive<double>::t_event_t> pinchEvents;
    for (int cell = 3; cell < cellCount; cell++) // including the last cells, see findThinTipCell()
        pinchEvents.emplace_back(x[squaredRadiusIndex(cell)] - pinchRadius * pinchRadius,
                                 kw::direction = event_direction::negative);
    return taylor_adaptive<double>{odes, std::move(initialState), kw::tol = 1e-10, kw::compact_mode = true,
                                   kw::t_events = pinchEvents};
}

// Hemispherical drop h = sqrt(h0^2 - z^2) at the nozzle, moving at vjet (paper, Sec. II).
vector<double> hemisphericalInitialState() {
    vector<double> state(stateSize, meanNozzleVelocity);
    for (int cell = 0; cell < cellCount; cell++) state[squaredRadiusIndex(cell)] = 1.0 - pow((cell + 0.5) / cellCount, 2);
    state[jetLengthIndex] = 1.0;
    return state;
}

bool isPhysical(JetState jet) {
    const bool allFinite = all_of(jet.values, jet.values + stateSize, [](double value) { return isfinite(value); });
    return allFinite && *min_element(jet.values, jet.values + cellCount) > 0.0;
}

// Pinch-off, absorption and coalescence
// Redistributes the cells over the jet [0, newLength] by linear interpolation of the old grid.
void remapGrid(JetState jet, double time, double newLength) {
    const double oldLength = jet.length(), dz = jet.cellWidth();
    vector<double> a(jet.values, jet.values + cellCount), v(cellCount + 1);
    v[0] = nozzleVelocity(time);
    for (int face = 1; face <= cellCount; face++) v[face] = jet.faceVelocity(face);

    auto squaredRadiusAt = [&](double z) { // from the cell centres, with a = 0 at the tip
        double fractionalCell = z / dz - 0.5;
        if (fractionalCell <= 0) return a[0];
        if (fractionalCell >= cellCount - 1) return max(0.0, a[cellCount - 1] * (oldLength - z) / (0.5 * dz));
        int cell = int(fractionalCell);
        return a[cell] + (fractionalCell - cell) * (a[cell + 1] - a[cell]);
    };
    auto velocityAt = [&](double z) { // from the faces
        double fractionalFace = min(z, oldLength) / dz;
        int face = min(int(fractionalFace), cellCount - 1);
        return v[face] + (fractionalFace - face) * (v[face + 1] - v[face]);
    };
    for (int cell = 0; cell < cellCount; cell++)
        jet.squaredRadius(cell) = squaredRadiusAt((cell + 0.5) * newLength / cellCount);
    for (int face = 1; face <= cellCount; face++) jet.faceVelocity(face) = velocityAt(face * newLength / cellCount);
    jet.length() = newLength;
}

// The thinnest local minimum of h below maxNeckRadius that has a real bulge (a drop) downstream of it; -1 if none.
int findNeck(JetState jet, double maxNeckRadius) {
    int thinnestNeck = -1;
    double largestDownstream = 0.0; // largest a downstream of the cell being tested
    for (int cell = cellCount - 1; cell > 2; cell--) {
        const double a = jet.squaredRadius(cell);
        largestDownstream = max(largestDownstream, a);
        if (cell >= cellCount - 3 || a >= maxNeckRadius * maxNeckRadius) continue;
        const bool isLocalMinimum = a <= jet.squaredRadius(cell - 1) && a <= jet.squaredRadius(cell + 1);
        const bool hasBulgeDownstream = largestDownstream > 100.0 * pinchRadius * pinchRadius;
        if (isLocalMinimum && hasBulgeDownstream && (thinnestNeck < 0 || a < jet.squaredRadius(thinnestNeck)))
            thinnestNeck = cell;
    }
    return thinnestNeck;
}

// The cells downstream of the neck become a drop, and the jet is shortened to end at the neck.
Drop pinchOff(JetState jet, int neckCell, double time) {
    const double dz = jet.cellWidth();
    Drop drop{0.0, 0.0, 0.0, time, time + 1.0};
    for (int cell = neckCell + 1; cell < cellCount; cell++) {
        const double cellVolume = PI * jet.squaredRadius(cell) * dz;
        drop.volume += cellVolume;
        drop.momentum += cellVolume * 0.5 * (jet.faceVelocity(cell) + jet.faceVelocity(cell + 1));
        drop.position += cellVolume * (cell + 0.5) * dz;
    }
    drop.position /= drop.volume;
    remapGrid(jet, time, (neckCell + 0.5) * dz);
    return drop;
}

// The cell nearest the tip that has thinned to maxRadius without being a neck to findNeck(): one of the last three cells,
// or a thread with no real bulge downstream. Left alone, it would run on through zero. -1 if none.
int findThinTipCell(JetState jet, double maxRadius) {
    for (int cell = cellCount - 1; cell > 2; cell--)
        if (jet.squaredRadius(cell) <= maxRadius * maxRadius) return cell;
    return -1;
}

// Cuts the jet at the upstream face of `thinCell` and returns what was beyond it.
Drop cutTip(JetState jet, int thinCell, double time) {
    const double dz = jet.cellWidth();
    Drop piece{0.0, 0.0, 0.0, time, time + 1.0};
    for (int cell = thinCell; cell < cellCount; cell++) {
        const double cellVolume = PI * jet.squaredRadius(cell) * dz;
        piece.volume += cellVolume;
        piece.momentum += cellVolume * 0.5 * (jet.faceVelocity(cell) + jet.faceVelocity(cell + 1));
        piece.position += cellVolume * (cell + 0.5) * dz;
    }
    piece.position /= piece.volume;
    remapGrid(jet, time, thinCell * dz);
    return piece;
}

// Index of a slower drop the jet tip has reached; -1 if none. A drop is not a sphere yet when it pinches off, so its
// sphere can overlap the tip it has just left. That is not a catch: the two must first part, or stay in touch for one tc.
int findDropCaughtByTip(JetState jet, vector<Drop>& drops) {
    for (size_t i = 0; i < drops.size(); i++) {
        if (drops[i].rearEdge() - jet.length() >= coalescenceGap) drops[i].freeUntil = 0.0;
        else if (jet.tipVelocity() > drops[i].velocity() && drops[i].time >= drops[i].freeUntil) return int(i);
    }
    return -1;
}

// Adds the drop's mass and momentum to the tip cells it overlaps.
void absorbDropIntoTip(JetState jet, const Drop& drop) {
    const double dz = jet.cellWidth();
    const int receivingCells = clamp(int(2.0 * drop.radius() / dz), 1, cellCount - 1);
    const double addedSquaredRadius = drop.volume / (PI * receivingCells * dz);
    const int firstCell = cellCount - receivingCells;
    for (int cell = firstCell; cell < cellCount; cell++) jet.squaredRadius(cell) += addedSquaredRadius;
    for (int face = firstCell; face <= cellCount; face++) { // mass-weighted face velocity
        const double oldSquaredRadius = jet.squaredRadius(min(face, cellCount - 1)) - addedSquaredRadius;
        jet.faceVelocity(face) = (oldSquaredRadius * jet.faceVelocity(face) + addedSquaredRadius * drop.velocity())
                               / (oldSquaredRadius + addedSquaredRadius);
    }
}

// Merges touching drops that are approaching each other (conserves volume and momentum). All drops must be at one time.
void coalesceTouchingDrops(vector<Drop>& drops) {
    sort(drops.begin(), drops.end(), [](const Drop& p, const Drop& q) { return p.position < q.position; });
    for (size_t i = 1; i < drops.size();) {
        Drop &behind = drops[i - 1], &ahead = drops[i];
        if (ahead.rearEdge() - behind.frontEdge() < coalescenceGap && behind.velocity() > ahead.velocity()) {
            const double volume = behind.volume + ahead.volume;
            behind = {volume, behind.momentum + ahead.momentum,
                      (behind.volume * behind.position + ahead.volume * ahead.position) / volume, behind.time};
            drops.erase(drops.begin() + i);
        } else i++;
    }
}

// Drop flight

void advanceDrop(Drop& drop, double toTime, const AcousticWave& acousticWave) {
    if (toTime <= drop.time) return;
    // Acoustic Forcing: radiation force on a detached drop
    if (acousticWave.actsOnDrops) {
        double velocity = drop.velocity();
        advanceDropInAcousticWave(acousticWave, drop.radius(), drop.position, velocity, drop.time, toTime);
        drop.momentum = drop.volume * velocity;
        drop.time = toTime;
        return;
    }
    // Free flight
    drop.position += drop.velocity() * (toTime - drop.time);
    drop.time = toTime;
}

void advanceDrops(vector<Drop>& drops, double toTime, const AcousticWave& acousticWave) {
    for (Drop& drop : drops) advanceDrop(drop, toTime, acousticWave);
}

// Output

filesystem::path createRunDirectory() {
    if (const string chosen = parameter("runDirectory", ""); !chosen.empty()) { // REMOTE CONTROL
        filesystem::create_directories(chosen);
        return chosen;
    }
    char stamp[32];
    const time_t now = std::time(nullptr);
    strftime(stamp, sizeof stamp, "%Y%m%d_%H%M%S", localtime(&now));
    auto directory = filesystem::path("results") / stamp;
    filesystem::create_directories(directory);
    return directory;
}

struct OutputFiles {
    ofstream jet, drops, events, neck;

    explicit OutputFiles(const filesystem::path& directory)
        : jet(directory / "jet.csv"), drops(directory / "drops.csv"), events(directory / "events.csv"),
          neck(directory / "neck.csv") {
        jet << "t_us,L_um";
        for (int cell = 0; cell < cellCount; cell++) jet << ",h" << cell;
        jet << "\n";
        drops << "t_us,z_um,R_um,v_ms\n";
        events << "t_us,type,z_um,R_um,v_ms\n";
        neck << "event,t_us,hmin_um" << endl;
        jet.flush(), drops.flush(), events.flush(); // never leave an empty file (synced folders replace them)
    }

    void writeFrame(double time, JetState jetState, const vector<Drop>& flyingDrops) {
        jet << time * toMicroseconds << "," << jetState.length() * toMicrometres;
        for (int cell = 0; cell < cellCount; cell++) jet << "," << sqrt(jetState.squaredRadius(cell)) * toMicrometres;
        jet << endl;
        for (const Drop& drop : flyingDrops)
            drops << format("{},{},{},{}\n", time * toMicroseconds, drop.position * toMicrometres,
                            drop.radius() * toMicrometres, drop.velocity() * toMetresPerSecond);
        drops.flush(), neck.flush();
    }

    void writeEvent(const string& type, double time, const Drop& drop) {
        events << format("{},{},{},{},{}", time * toMicroseconds, type, drop.position * toMicrometres,
                         drop.radius() * toMicrometres, drop.velocity() * toMetresPerSecond) << endl;
    }

    void writeNeck(int pinchCount, double time, double neckRadius) {
        neck << pinchCount << "," << time * toMicroseconds << "," << neckRadius * toMicrometres << "\n";
    }
};

// The breakup model's inputs as rows of "quantity,value,unit", for plotting scripts.
string runParameterRows() {
    return format("quantity,value,unit\n"
                  "nozzle_radius,{},um\njet_velocity,{},m/s\nforcing_frequency,{},kHz\nnozzle_modulation,{},\n"
                  "liquid_density,{},kg/m^3\nsurface_tension,{},N/m\nviscosity,{},mPa s\nohnesorge,{},\nweber,{},\n"
                  "capillary_time,{},us\ncell_count,{},\npinch_radius,{},nm\n"
                  "flow_rate_noise,{},\nflow_rate_noise_seed,{},\nflow_rate_noise_corner,{},kHz\nend_time,{},us\n"
                  "starting_ripple,{},nm\nstarting_ripple_seed,{},\n",
                  jetRadius * 1e6, jetVelocity, forcingAngularFrequency / (2 * PI) / capillaryTime * 1e-3,
                  nozzleModulation, liquidDensity, surfaceTension, viscosity * 1e3, ohnesorgeNumber,
                  meanNozzleVelocity * meanNozzleVelocity, toMicroseconds, cellCount, pinchRadius * jetRadius * 1e9,
                  flowRateNoise, flowRateNoiseSeed, flowRateNoiseCorner * 1e-3, endTime * toMicroseconds,
                  startingRipple * 1e9, startingRippleSeed);
}

double secondsSince(chrono::steady_clock::time_point start) {
    return chrono::duration<double>(chrono::steady_clock::now() - start).count();
}

// Simulation

int main(int argc, char** argv) {
    cout << unitbuf;
    if (argc > 1) endTime = stod(argv[1]) * 1e-6 / capillaryTime;
    flowRateNoiseModes = synthesiseFlowRateNoise(endTime);
    for (const NoiseMode& mode : synthesiseStartingRipple()) flowRateNoiseModes.push_back(mode);

    // ACOUSTIC STANDING WAVE: settings (acousticForcing.hpp), each one remote-controllable under its own name
    AcousticWaveSettings acousticSettings = demoAcousticWave;
    acousticSettings.actsOnJet = parameter("actsOnJet", acousticSettings.actsOnJet) != 0.0;
    acousticSettings.actsOnDrops = parameter("actsOnDrops", acousticSettings.actsOnDrops) != 0.0;
    acousticSettings.pressureAmplitude = parameter("pressureAmplitude", acousticSettings.pressureAmplitude);
    acousticSettings.dropletSpacing = parameter("dropletSpacing", acousticSettings.dropletSpacing);
    acousticSettings.pressureNodesPerDropletSpacing =
        int(parameter("pressureNodesPerDropletSpacing", acousticSettings.pressureNodesPerDropletSpacing));
    acousticSettings.patternVelocity = parameter("patternVelocity", acousticSettings.patternVelocity);
    acousticSettings.nodePositionAtStart = parameter("nodePositionAtStart", acousticSettings.nodePositionAtStart);

    const auto runDirectory = createRunDirectory();
    reportRemoteControl(); // after the last parameter() call
    OutputFiles output(runDirectory);
    ofstream parameterFile(runDirectory / "parameters.csv");
    parameterFile << runParameterRows();

    const AcousticWave acousticWave = makeAcousticWave(acousticSettings, liquidDensity, jetRadius, capillaryTime);
    ofstream(runDirectory / "acoustic.txt") << describeAcousticWave(acousticWave);
    parameterFile << acousticWaveParameterRows(acousticWave);
    parameterFile.close();

    cout << format("Oh = {:.4f}, We = {:.3f}, tc = {:.3f} us, f = {:.2f} kHz, N = {}, flow-rate noise +-{:.1f}%\n",
                   ohnesorgeNumber, meanNozzleVelocity * meanNozzleVelocity, toMicroseconds,
                   forcingAngularFrequency / (2 * PI) / capillaryTime * 1e-3, cellCount, 100 * flowRateNoise)
         << describeAcousticWave(acousticWave) << "Output: " << runDirectory.string() << "\n";

    if (startingRipple > 0.0)
        cout << format("Starting ripple {:.3g} nm rms (thermal estimate for this liquid at 20 C: {:.3g} nm)\n", startingRipple * 1e9,
                       1e9 * sqrt(1.380649e-23 * 293.15 / (2.0 * sqrt(2.0) * PI * PI * surfaceTension)));

    const auto start = chrono::steady_clock::now();
    auto jetIntegrator = buildJetIntegrator(hemisphericalInitialState(), acousticWave);
    cout << format("Integrator built in {:.1f} s (order {})\n", secondsSince(start), jetIntegrator.get_order());

    vector<Drop> drops;
    int pinchCount = 0, caughtDrop = -1;
    // After every integrator step: move the drops along, log the neck radius, and stop if the tip has caught a drop
    auto afterEachStep = [&](taylor_adaptive<double>& integrator) {
        JetState jet{integrator.get_state_data()};
        advanceDrops(drops, integrator.get_time(), acousticWave);
        if (int neckCell = findNeck(jet, 0.5); neckCell >= 0)
            output.writeNeck(pinchCount, integrator.get_time(), sqrt(jet.squaredRadius(neckCell)));
        if (caughtDrop < 0) caughtDrop = findDropCaughtByTip(jet, drops);
        return caughtDrop < 0;
    };

    int frameCount = 0;
    for (double frameTime = 0.0; frameTime <= endTime;) {
        jetIntegrator.propagate_until(frameTime, kw::callback = afterEachStep, kw::max_delta_t = frameInterval);
        const double t = jetIntegrator.get_time();
        JetState jet{jetIntegrator.get_state_data()};
        advanceDrops(drops, t, acousticWave);
        if (!isPhysical(jet)) {
            cout << format("Solver failed at t = {:.2f} us\n", t * toMicroseconds);
            break;
        }
        if (int neckCell = findNeck(jet, pinchRadius * (1.0 + 1e-6)); neckCell >= 0) {
            drops.push_back(pinchOff(jet, neckCell, t));
            const Drop& drop = drops.back();
            output.writeEvent("pinch", t, drop);
            cout << format("t = {:7.2f} us  pinch-off at z = {:6.1f} um   R = {:5.2f} um  v = {:.2f} m/s\n",
                           t * toMicroseconds, jet.length() * toMicrometres, drop.radius() * toMicrometres,
                           drop.velocity() * toMetresPerSecond);
            pinchCount++;
            continue;
        }
        if (int thinCell = findThinTipCell(jet, pinchRadius * (1.0 + 1e-6)); thinCell >= 0) {
            // A piece of drop size (R > 10 pinch radii, as in findNeck) leaves as a drop; a shred goes back into the tip
            const Drop piece = cutTip(jet, thinCell, t);
            if (piece.radius() > 10.0 * pinchRadius) {
                drops.push_back(piece);
                output.writeEvent("pinch", t, piece);
                pinchCount++;
            } else {
                absorbDropIntoTip(jet, piece);
            }
            jetIntegrator.reset_cooldowns(); // the cells have changed: let every pinch event fire again
            continue;
        }
        if (caughtDrop >= 0) {
            absorbDropIntoTip(jet, drops[caughtDrop]);
            output.writeEvent("absorbed", t, drops[caughtDrop]);
            drops.erase(drops.begin() + caughtDrop);
            caughtDrop = -1;
            continue;
        }

        // Output time
        coalesceTouchingDrops(drops);
        output.writeFrame(t, jet, drops);
        frameTime += frameInterval;
        if (++frameCount % 10 == 0) // heartbeat every 10 frames
            cout << format("t = {:7.2f} us  total jet length = {:6.1f} um\n", t * toMicroseconds,
                           jet.length() * toMicrometres);
    }
    cout << format("Done in {:.1f} s, {} pinch-offs\n", secondsSince(start), pinchCount);
}
