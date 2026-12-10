"""Finishes of the automatic module and the strap, added to the material table."""
from .materials import finish, RHODIUM, STEEL

TUNGSTEN = [0.50, 0.49, 0.47]          # sintered tungsten heavy alloy: darker and warmer than steel
SPRING = [0.56, 0.58, 0.63]


def table():
    m = {}
    # oscillating weight: rhodium-plated plate with Geneva stripes, heavy-metal rim grained in the lathe
    m['rotor_plate_top'] = finish(RHODIUM, 0.20, 'geneva', 0.80, scale=1.9, angle=0.0, groove=0.18, pitch=0.009, seed=5.0, uneven=0.12, scratch=0.08)
    m['rotor_plate_bevel'] = finish(RHODIUM, 0.03, peel=0.004, scratch=0.25)
    m['rotor_plate_wall'] = finish(RHODIUM, 0.24, 'wall', 0.70, groove=0.25, pitch=0.012)
    m['rotor_plate_under'] = finish(RHODIUM, 0.32, 'circular', 0.6, groove=0.3, pitch=0.02)
    m['rotor_rim_top'] = finish(TUNGSTEN, 0.24, 'circular', 0.82, groove=0.24, pitch=0.010, uneven=0.6, scratch=0.3)
    m['rotor_rim_under'] = finish(TUNGSTEN, 0.30, 'circular', 0.7, groove=0.3, pitch=0.02)
    m['rotor_rim_wall'] = finish(TUNGSTEN, 0.24, 'wall', 0.75, groove=0.25, pitch=0.014)
    m['rotor_rim_bevel'] = finish(TUNGSTEN, 0.045, peel=0.005, scratch=0.6)
    m['bearing_ball'] = finish(STEEL, 0.02)
    # pawl lever: straight-grained along its length, bright against the gilt wheels
    m['lever_top'] = finish(STEEL, 0.24, 'straight', 0.75, angle=0.0, groove=0.10, pitch=0.005, uneven=0.4)
    # the bridle is the same alloy as the mainspring, left bright
    m['bridle'] = finish(SPRING, 0.20)
    m['bridle_edge'] = finish(SPRING, 0.28)
    m['rubber'] = {'program': 'rubber', 'inputs': {'color': [0.012, 0.012, 0.013], 'roughness': 0.5, 'dust': 0.012}}
    return m
