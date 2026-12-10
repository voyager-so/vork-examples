"""Material table: every finish name used by the parts maps to a vork material."""
import numpy as np

RHODIUM = [0.77, 0.755, 0.74]
GILT = [0.96, 0.73, 0.36]
GOLD = [1.0, 0.74, 0.32]
STEEL = [0.63, 0.64, 0.66]
BRASS = [0.90, 0.76, 0.42]
GLUCYDUR = [0.93, 0.76, 0.43]
STRIPE_ANGLE = np.radians(62.0)


def finish(color, roughness, kind='plain', anisotropy=0.0, **extra):
    inputs = {'color': color, 'roughness': roughness, 'anisotropy': anisotropy, 'finish': kind}
    inputs.update(extra)
    return {'program': 'finish', 'inputs': inputs}


def ruby():
    return {'inputs': {
        'base_weight': 0.0, 'transmission_weight': 1.0, 'transmission_color': [0.80, 0.02, 0.07],
        'transmission_depth': 0.0005, 'specular_ior': 1.77, 'specular_roughness': 0.0,
        'transmission_dispersion_scale': 1.0, 'transmission_dispersion_abbe_number': 72.0}}


# Heat blue: a magnetite film of about 60 nm on polished steel. The film absorbs, so a blued
# screw is far darker than bare steel: near black except where it mirrors a light, and a deep
# blue there. The oxide is never quite even, which lets the colour drift toward violet.
BLUE = dict(film=0.8, film_thickness=0.062, film_ior=2.4, film_var=0.009)
BLUED = [0.36, 0.37, 0.40]
PERLAGE = dict(overlap=0.45, extent=16.0, uneven=0.3)


def table():
    m = {}
    # bridges and cocks: rhodium-plated, Cotes de Geneve on top, polished anglage, drawn flanks
    m['bridge_top'] = finish(RHODIUM, 0.20, 'geneva', 0.80, scale=1.55, angle=STRIPE_ANGLE, groove=0.18, pitch=0.009, uneven=0.12, scratch=0.05)
    m['bridge_bevel'] = finish(RHODIUM, 0.03, peel=0.004, scratch=0.25)
    m['bridge_wall'] = finish(RHODIUM, 0.24, 'wall', 0.70, groove=0.25, pitch=0.012, uneven=0.5)
    m['bridge_sink'] = finish(RHODIUM, 0.04)
    m['bridge_under'] = finish(RHODIUM, 0.42, 'frosted', groove=0.35, pitch=0.006)
    m['bridge_deck'] = finish(RHODIUM, 0.21, 'perlage', 0.78, scale=0.62, groove=0.10, pitch=0.0045, seed=3.0, **PERLAGE)
    # mainplate: perlage
    m['plate_top'] = finish(RHODIUM, 0.21, 'perlage', 0.80, scale=0.85, groove=0.10, pitch=0.0045, **PERLAGE)
    m['plate_pocket'] = finish(RHODIUM, 0.21, 'perlage', 0.78, scale=0.62, groove=0.10, pitch=0.0045, seed=7.0, **PERLAGE)
    m['plate_wall'] = finish(RHODIUM, 0.30, 'wall', 0.6, groove=0.3, pitch=0.014)
    m['plate_bevel'] = finish(RHODIUM, 0.05)
    m['plate_bottom'] = finish(RHODIUM, 0.42, 'frosted', groove=0.35, pitch=0.006)
    # gilt train wheels: circular grain on the faces, bright cut teeth and bevels
    m['gold_grain'] = finish(GILT, 0.19, 'circular', 0.78, groove=0.20, pitch=0.007, uneven=0.6)
    m['gold_wall'] = finish(GILT, 0.14)
    m['gold_window'] = finish(GILT, 0.20, 'wall', 0.5, groove=0.2, pitch=0.01)
    m['gold_bevel'] = finish(GILT, 0.04, peel=0.004)
    m['gold_polish'] = finish(GOLD, 0.035, peel=0.004, scratch=0.3)
    m['gold_slot'] = finish(GOLD, 0.25)
    m['barrel_wall'] = finish(GILT, 0.22, 'wall', 0.6, groove=0.2, pitch=0.012)
    m['barrel_lid'] = finish(GILT, 0.19, 'snail', 0.75, scale=22.0, groove=0.22, pitch=0.010)
    # steel
    m['steel_polish'] = finish(STEEL, 0.04, peel=0.003, scratch=0.3)
    m['steel_black'] = finish(STEEL, 0.012, scratch=0.12)   # black polish: a flat mirror, with the odd hairline
    m['steel_pivot'] = finish(STEEL, 0.03)
    m['steel_pinion'] = finish(STEEL, 0.06)
    m['steel_flat'] = finish(STEEL, 0.16, 'straight', 0.6, angle=0.6, groove=0.18, pitch=0.006, uneven=0.6)
    m['steel_grain'] = finish(STEEL, 0.20, 'straight', 0.78, angle=0.3, groove=0.20, pitch=0.006, uneven=0.6, scratch=0.08)
    m['steel_circ'] = finish(STEEL, 0.18, 'circular', 0.78, groove=0.20, pitch=0.006, uneven=0.6)
    m['steel_snail'] = finish(STEEL, 0.17, 'snail', 0.80, scale=18.0, groove=0.20, pitch=0.007, uneven=0.5, scratch=0.08)
    m['steel_wall'] = finish(STEEL, 0.22, 'wall', 0.6, groove=0.22, pitch=0.010)
    m['steel_bevel'] = finish(STEEL, 0.03, peel=0.003, scratch=0.2)
    m['steel_slot'] = finish(STEEL, 0.30)
    # heat-blued steel
    m['blued_polish'] = finish(BLUED, 0.028, scratch=0.25, peel=0.002, **BLUE)
    m['blued_slot'] = finish(BLUED, 0.30, 'wall', 0.5, groove=0.3, pitch=0.006, **BLUE)
    # balance
    m['balance_top'] = finish(GLUCYDUR, 0.14, 'circular', 0.7, groove=0.16, pitch=0.008)
    m['balance_wall'] = finish(GLUCYDUR, 0.10)
    m['balance_bevel'] = finish(GLUCYDUR, 0.035)
    m['brass'] = finish(BRASS, 0.12)
    m['ruby'] = ruby()
    # dial: silvered and grained, snailed small seconds, black print, polished applied markers
    SILVER = [0.90, 0.89, 0.86]
    m['dial_face'] = finish(SILVER, 0.30, 'sunray', 0.78, scale=6.0, groove=0.22, pitch=0.012)      # sunray-brushed silver
    m['dial_sub'] = finish(SILVER, 0.30, 'circular', 0.65, groove=0.22, pitch=0.022, centre=[0.0, -7.6])
    m['dial_step'] = finish(SILVER, 0.12)
    m['dial_edge'] = finish(SILVER, 0.4)
    m['dial_back'] = finish(BRASS, 0.4)
    m['dial_ink'] = {'inputs': {'base_color': [0.004, 0.004, 0.005], 'specular_roughness': 0.35, 'specular_ior': 1.45}}
    m['index_top'] = finish(RHODIUM, 0.02)
    m['index_bevel'] = finish(RHODIUM, 0.025)
    m['index_side'] = finish(RHODIUM, 0.05)
    # case: 316L steel, polished bezel and bevels, brushed flanks and lug tops
    CASE = [0.62, 0.63, 0.64]
    m['case_polish'] = finish(CASE, 0.03, peel=0.006, scratch=2.5, smudge=0.08)
    m['case_flank'] = finish(CASE, 0.24, 'wall', 0.8, groove=0.25, pitch=0.02, uneven=0.7, scratch=0.5)
    m['case_brushed_top'] = finish(CASE, 0.24, 'circular', 0.8, groove=0.25, pitch=0.02, uneven=0.7, scratch=0.5)
    m['case_brushed_flat'] = finish(CASE, 0.24, 'circular', 0.8, groove=0.25, pitch=0.02, uneven=0.7, scratch=0.5)
    m['case_back'] = finish(CASE, 0.22, 'circular', 0.8, groove=0.25, pitch=0.018, uneven=0.7, scratch=1.0, smudge=0.16)
    m['case_inner'] = finish(CASE, 0.35)
    m['case_ring'] = finish(CASE, 0.30, 'wall', 0.6, groove=0.3, pitch=0.02)
    m['rehaut'] = finish(CASE, 0.20, 'wall', 0.75, groove=0.25, pitch=0.015)
    m['case_engrave'] = {'inputs': {'base_color': [0.03, 0.03, 0.032], 'specular_roughness': 0.5}}
    m['steel_grainless'] = finish(STEEL, 0.2)
    m['sapphire'] = {'inputs': {
        'base_weight': 0.0, 'transmission_weight': 1.0, 'transmission_color': [1.0, 1.0, 1.0], 'specular_ior': 1.77,
        'specular_roughness': 0.0, 'thin_film_weight': 1.0, 'thin_film_thickness': 0.10, 'thin_film_ior': 1.38}}
    m['holder_top'] = finish(BRASS, 0.24, 'circular', 0.8, groove=0.3, pitch=0.03)
    m['holder_flat'] = finish(BRASS, 0.3)
    m['holder_wall'] = finish(BRASS, 0.26, 'wall', 0.8, groove=0.3, pitch=0.03)
    m['holder_bevel'] = finish(BRASS, 0.08)
    # bench dust: skin flakes and grit are pale and matt; the odd dark grain; cotton lint, some of it dyed
    m['dust'] = {'inputs': {'base_color': [0.55, 0.52, 0.47], 'specular_roughness': 0.8}}
    m['dust_dark'] = {'inputs': {'base_color': [0.09, 0.08, 0.07], 'specular_roughness': 0.6}}
    m['lint'] = {'inputs': {'base_color': [0.72, 0.71, 0.68], 'specular_roughness': 0.6}}
    m['lint_blue'] = {'inputs': {'base_color': [0.10, 0.17, 0.38], 'specular_roughness': 0.6}}
    m['engrave_fill'] = finish(GOLD, 0.34, 'frosted', groove=0.5, pitch=0.012)
    m['engrave_wall'] = finish(GOLD, 0.25)
    return m
