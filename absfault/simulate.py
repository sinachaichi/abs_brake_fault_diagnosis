# -*- coding: utf-8 -*-

"""Simulated vibration records of a hydraulic anti-lock brake test rig.

All data in this project is synthetic. A quarter vehicle model with a tyre
friction curve, a hydraulic pressure model and a slip based ABS controller
gives speed, wheel speed, pressure and valve events. These drive friction
noise, pressure pulses and structural modes, which add up to the signal of an
accelerometer next to the brake disc.

A session stands for one assembly of the rig. It has its own modal
frequencies, damping, friction, gains and sensor offset, and one severity per
fault. Records from one session are therefore alike, and training and test
data must be separated by session.
"""
import numpy as np
from scipy.signal import lfilter

FS = 24000
N_SAMPLES = 16384
DT = 1.0 / 2000
GRAVITY = 9.81

CLASS_NAMES = [
    'healthy',
    'air in brake fluid',
    'oil on brake disc',
    'drum lining wear',
    'disc pad wear',
    'reservoir leak',
    'drum out of round',
]
HEALTHY, AIR, OIL, DRUM_WEAR, PAD_WEAR, LEAK, DRUM_OVAL = range(7)

MASS = 350.0            # kg on one wheel
RADIUS = 0.30           # m, tyre
INERTIA = 1.0           # kg m^2, wheel
SPEED = 50 / 3.6        # m/s
SUPPLY = 10e6           # Pa
PISTON_AREA = 2.0e-3    # m^2
DISC_RADIUS = 0.11      # m, effective
DRUM_GAIN = 4.0e-5      # N m / Pa

# name: (frequency in Hz, damping ratio)
MODES = {
    'hydraulic': (130.0, 0.12),
    'drum': (900.0, 0.03),
    'caliper': (1900.0, 0.025),
    'squeal': (5200.0, 0.01),
    'cavitation': (7500.0, 0.05),
}


def make_session(rng):
    """Random properties of one rig assembly."""
    names = sorted(MODES)
    return {
        'frequency': dict((n, MODES[n][0] * (1 + 0.015 * rng.randn()))
                          for n in names),
        'damping': dict((n, MODES[n][1] * np.exp(0.10 * rng.randn()))
                        for n in names),
        'gain': dict((n, np.exp(0.15 * rng.randn())) for n in names),
        'pad_friction': 0.40 + 0.02 * rng.randn(),
        'road_friction': 0.85 + 0.03 * rng.randn(),
        'sensor_gain': 1 + 0.03 * rng.randn(),
        'sensor_noise': 0.02 * np.exp(0.2 * rng.randn()),
        'offset': 0.01 * rng.randn(),
        'severity': rng.uniform(0.2, 1.0, len(CLASS_NAMES)),
    }


def tyre_friction(slip, peak):
    """Magic formula for longitudinal friction."""
    return peak * np.sin(1.6 * np.arctan(10.0 * slip))


def simulate_stop(session, fault, severity, rng, duration=1.4):
    """Integrate the braking manoeuvre. Returns a dict of time histories."""
    s = severity
    speed0 = SPEED * (1 + 0.03 * rng.randn())
    supply = SUPPLY * (1 + 0.05 * rng.randn())
    friction = session['pad_friction']
    drum_gain = DRUM_GAIN
    build, dump, decay, slack = 0.05, 0.03, 0.0, 0.004
    ovality = 0.02
    if fault == AIR:            # compressible fluid: slow, soft pressure
        build *= 1 + 3 * s
        dump *= 1 + 1.5 * s
    elif fault == OIL:          # lower friction between pad and disc
        friction *= 1 - 0.6 * s
    elif fault == DRUM_WEAR:    # longer shoe travel before contact
        slack += 0.04 * s
        drum_gain *= 1 - 0.2 * s
    elif fault == LEAK:         # supply pressure is low and keeps falling
        supply *= 1 - 0.35 * s
        decay = 0.4 * s
    elif fault == DRUM_OVAL:    # torque varies twice per revolution
        ovality += 0.35 * s
        drum_gain *= 1 - 0.3 * s

    n = int(duration / DT)
    v, omega, p, drum_p, theta = speed0, speed0 / RADIUS, 0.0, 0.0, 0.0
    theta = rng.uniform(0, 2 * np.pi)
    disc_gain = 2 * friction * PISTON_AREA * DISC_RADIUS
    out = np.zeros((n, 5))
    events = []
    state = 'build'
    load = MASS * GRAVITY
    for i in range(n):
        slip = min(max((v - omega * RADIUS) / max(v, 0.5), 0.0), 1.0)
        if v < 2.0:
            new_state = 'hold'
        elif slip > 0.20:
            new_state = 'dump'
        elif slip > 0.12 and state != 'build':
            new_state = 'hold'
        else:
            new_state = 'build'
        if new_state != state:
            events.append((i * DT, p / SUPPLY, new_state))
            state = new_state

        if state == 'build':
            p += DT * (supply * np.exp(-decay * i * DT) - p) / build
        elif state == 'dump':
            p -= DT * p / dump
        drum_p += DT * (p - drum_p) / slack
        drum_torque = (drum_gain * drum_p *
                       (1 + ovality * np.cos(2 * theta)))
        torque = disc_gain * p + drum_torque
        grip = tyre_friction(slip, session['road_friction']) * load
        v = max(v - DT * grip / MASS, 0.1)
        omega = max(omega + DT * (grip * RADIUS - torque) / INERTIA, 0.0)
        theta += DT * omega
        out[i] = v, omega, p, drum_p, theta
    return {'time': np.arange(n) * DT, 'speed': out[:, 0],
            'omega': out[:, 1], 'pressure': out[:, 2],
            'drum_pressure': out[:, 3], 'angle': out[:, 4],
            'events': events, 'ovality': ovality,
            'friction': friction / session['pad_friction']}


def resonate(force, frequency, damping):
    """Response of one mode, scaled to unit RMS for unit white noise."""
    w = 2 * np.pi * frequency / FS
    r = np.exp(-damping * w)
    a1, a2 = -2 * r * np.cos(w * np.sqrt(1 - damping ** 2)), r ** 2
    power = (1 + a2) / ((1 - a2) * ((1 + a2) ** 2 - a1 ** 2))
    return lfilter([1 / np.sqrt(power)], [1, a1, a2], force)


def vibration(session, stop, fault, severity, rng):
    """Accelerometer signal in g for the whole braking manoeuvre."""
    s = severity
    n = int(len(stop['time']) * DT * FS)
    t = np.arange(n) / float(FS)

    def at_fs(name):
        return np.interp(t, stop['time'], stop[name])

    freq = dict(session['frequency'])
    rough, squeal = 1.0, 1.0
    if fault == AIR:
        freq['hydraulic'] /= np.sqrt(1 + 2 * s)
    elif fault == OIL:
        squeal *= 1 - 0.7 * s
    elif fault == DRUM_WEAR:    # thinner lining, stiffer contact
        freq['drum'] *= 1 + 0.10 * s
    elif fault == PAD_WEAR:     # 15.5 mm down to 12.5 mm at full severity
        freq['caliper'] /= np.sqrt(1 - 3.0 / 15.5 * s)
        rough *= 1 + 0.5 * s
        squeal *= 1 + 1.0 * s

    sliding = at_fs('omega') * RADIUS / SPEED
    angle = at_fs('angle')
    disc_level = (np.sqrt(np.maximum(at_fs('pressure') / SUPPLY * sliding, 0))
                  * stop['friction'] * (1 + 0.15 * np.cos(angle)))
    drum_level = (np.sqrt(np.maximum(at_fs('drum_pressure') / SUPPLY *
                                     sliding, 0))
                  * (1 + 2 * stop['ovality'] * np.cos(2 * angle)))
    disc_noise = disc_level * rng.randn(n)
    drum_noise = drum_level * rng.randn(n)

    # Pressure pulses from the valves, and shoe contact after pressure build.
    valve, shoe = np.zeros(n), np.zeros(n)
    for when, level, kind in stop['events']:
        strength = (0.3 + level) * (1 + 0.1 * rng.randn())
        i = int(when * FS)
        if i < n:
            valve[i] += 25 * strength * (-1 if kind == 'dump' else 1)
        if fault == DRUM_WEAR and kind == 'build':
            j = i + int((0.004 + 0.02 * s) * FS)
            if j < n:
                shoe[j] += 30 * s * strength

    burst = np.zeros(n)
    if fault == LEAK:           # air drawn in at the pump: collapsing bubbles
        hits = rng.rand(n) < 80.0 * s / FS
        burst[hits] = 12 * rng.exponential(1.0, int(hits.sum()))

    parts = {
        'hydraulic': 0.20 * valve,
        'drum': 0.35 * drum_noise + 0.35 * shoe + 0.05 * valve,
        'caliper': 0.60 * rough * disc_noise + 0.05 * valve,
        'squeal': 0.15 * squeal * disc_noise,
        'cavitation': 0.20 * burst,
    }
    x = np.zeros(n)
    for name in sorted(parts):
        x += session['gain'][name] * resonate(parts[name], freq[name],
                                              session['damping'][name])
    pump = 0.02 * np.sin(2 * np.pi * 60 * t + rng.uniform(0, 2 * np.pi))
    x = session['sensor_gain'] * (x + pump)
    x += session['offset'] + session['sensor_noise'] * rng.randn(n)
    step = 10.0 / 2 ** 15       # 16 bit converter, 10 g range
    return np.round(np.clip(x, -10, 10) / step) * step


def record(session, fault, rng):
    """One record of N_SAMPLES taken at a random moment of the stop."""
    severity = 0.0 if fault == HEALTHY else session['severity'][fault]
    stop = simulate_stop(session, fault, severity, rng)
    x = vibration(session, stop, fault, severity, rng)
    start = rng.randint(int(0.10 * FS), int(0.50 * FS))
    return x[start:start + N_SAMPLES], severity


def generate_session(index, n_records, seed=0):
    """List of (signal, fault, severity) for one session."""
    rng = np.random.RandomState([seed, index])
    session = make_session(rng)
    result = []
    for fault in range(len(CLASS_NAMES)):
        for _ in range(n_records):
            x, severity = record(session, fault, rng)
            result.append((x, fault, severity))
    return result


def generate_baseline(index, n_records=5, seed=0):
    """Healthy reference stops of the same rig as generate_session.

    They use their own random stream, so no record is shared with the
    session that is to be diagnosed.
    """
    session = make_session(np.random.RandomState([seed, index]))
    rng = np.random.RandomState([seed, index, 1])
    return [record(session, HEALTHY, rng)[0] for _ in range(n_records)]
