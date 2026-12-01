"""Heist crew built from MakeHuman CC0/CC-BY assets: outfits, poses and vork materials."""
import math
import numpy as np
import mh

SHAPE_A = {'caucasian-male-young': 1.0, 'universal-male-young-maxmuscle-averageweight': 0.5}
SHAPE_B = {'caucasian-male-young': 1.0, 'universal-male-young-averagemuscle-maxweight': 0.45}
SHAPE_C = {'caucasian-male-young': 1.0, 'universal-male-young-maxmuscle-averageweight': 0.8, 'male-young-averagemuscle-averageweight-maxheight': 0.2}

COVERALLS = ('mh_elvs_male_coveralls_1', 'elvs_male_coveralls_1.mhclo', {'wrinkle': 0.0045, 'seed': 1})
VEST = ('mh_mindfront_tactical_vest_male', 'mindfront_tactical_vest_male.mhclo')
HELMET = ('mh_culturalibre_motorcycle_helmet', 'culturalibre_motorcycle_helmet.mhclo')
BALACLAVA = ('mh_culturalibre_hero-heroine_hood_2', 'culturalibre_hero-heroine_hood_2.mhclo', {'eyeslot': (0.6, 0.13, 0.6)})
EYES = ('mh_eyes_high-poly', 'high-poly.mhclo')
BANDANA = ('mh_culturalibre_bandana_mask', 'culturalibre_bandana_mask.mhclo')
GLOVES = ('mh_toigo_gloves_short', 'toigo_gloves_short.mhclo', {'hand': True})
JACKET = ('mh_male_casualsuit05', 'male_casualsuit05.mhclo', {'wrinkle': 0.005, 'seed': 2})
SHIRT = ('mh_male_casualsuit03', 'male_casualsuit03.mhclo', {'wrinkle': 0.004, 'seed': 3})
BOOTS = ('mh_shoes03', 'shoes03.mhclo')
SNEAKERS = ('mh_shoes06', 'shoes06.mhclo')


def materials(img, mat, T):
    """Register images and materials for every garment part name produced by mh.build."""
    a = 'assets/'
    img('mh_cov_d', 'tex/mh_coveralls_dark.jpg'); img('mh_cov_n', 'tex/mh_cov_nrm.jpg', 'Non-Color')
    img('mh_vest_d', 'tex/mh_vest_diff.jpg'); img('mh_vest_n', 'tex/mh_vest_nrm2.jpg', 'Non-Color')
    img('mh_jkt_d', a + 'mh_male_casualsuit05/male_casualsuit05_diffuse.png'); img('mh_jkt_n', 'tex/mh_casual05_nrm2.jpg', 'Non-Color')
    img('mh_shirt_d', a + 'mh_male_casualsuit03/male_casualsuit03_diffuse.png'); img('mh_shirt_n', 'tex/mh_casual03_nrm2.jpg', 'Non-Color')
    img('mh_boot_d', a + 'mh_shoes03/shoes03_diffuse.png'); img('mh_snk_d', a + 'mh_shoes06/shoes06_diffuse.png')
    img('mh_band_d', a + 'mh_culturalibre_bandana_mask/bandana.jpg'); img('mh_band_n', a + 'mh_culturalibre_bandana_mask/bandana_normal.png', 'Non-Color')
    img('knit_n', 'tex/knit_nrm.png', 'Non-Color')
    img('mh_skin_d', a + 'mh_skin_young_caucasian_male/young_lightskinned_male_diffuse.png'); img('mh_eye_d', 'tex/mh_eye_dark.jpg')
    cloth = dict(specular_roughness=0.85, fuzz_weight=0.6, fuzz_roughness=0.6)
    M = {
        'body': mat('mh_skin', base_color=T('mh_skin_d'), specular_roughness=0.5, subsurface_weight=0.5, subsurface_radius=0.004, subsurface_color=[0.8, 0.35, 0.25]),
        EYES[0]: mat('mh_eyes', base_color=T('mh_eye_d'), specular_roughness=0.12, coat_weight=0.6, coat_roughness=0.05),
        COVERALLS[0]: mat('mh_coveralls', base_color=T('mh_cov_d'), geometry_normal=T('mh_cov_n'), specular_roughness=0.88, fuzz_weight=0.35, fuzz_roughness=0.6, fuzz_color=[0.12, 0.13, 0.16]),
        VEST[0]: mat('mh_vest', base_color=T('mh_vest_d'), geometry_normal=T('mh_vest_n'), specular_roughness=0.7, fuzz_weight=0.3, fuzz_color=[0.2, 0.2, 0.2]),
        HELMET[0]: mat('mh_helmet', base_color=[0.012, 0.012, 0.014], specular_roughness=0.18, coat_weight=1.0, coat_roughness=0.03),
        BALACLAVA[0]: mat('mh_balaclava', base_color=[0.018, 0.018, 0.02], geometry_normal=T('knit_n'), specular_roughness=0.9, fuzz_weight=0.7, fuzz_color=[0.06, 0.06, 0.065], fuzz_roughness=0.5),
        BANDANA[0]: mat('mh_bandana', base_color=T('mh_band_d'), geometry_normal=T('mh_band_n'), **cloth, fuzz_color=[0.4, 0.2, 0.2]),
        GLOVES[0]: mat('mh_gloves', base_color=[0.02, 0.02, 0.022], specular_roughness=0.42),
        JACKET[0]: mat('mh_jacket', base_color=T('mh_jkt_d'), geometry_normal=T('mh_jkt_n'), fuzz_color=[0.2, 0.2, 0.2], **cloth),
        SHIRT[0]: mat('mh_shirt', base_color=T('mh_shirt_d'), geometry_normal=T('mh_shirt_n'), fuzz_color=[0.25, 0.25, 0.25], **cloth),
        BOOTS[0]: mat('mh_boots', base_color=T('mh_boot_d'), specular_roughness=0.45),
        SNEAKERS[0]: mat('mh_sneakers', base_color=T('mh_snk_d'), specular_roughness=0.55),
    }
    return M


def v(*a):
    return np.array(a, float)


def carry(lean=8.0, stride=0.0, crate_h=0.0, look=(0, 0), arms_fwd=0.42):
    """Walking while carrying a crate at chest/waist height with both hands underneath it.
    stride: + left foot forward. crate_h shifts the hands up (m-ish)."""
    s = stride
    P = {
        'spine05': {'rot': ([1, 0, 0], -lean * 0.3)},
        'spine03': {'rot': ([1, 0, 0], -lean * 0.4)},
        'spine01': {'rot': ([1, 0, 0], lean * 0.3)},
        'neck01': {'rot': [([1, 0, 0], 6 + look[1]), ([0, 1, 0], look[0])]},
        # arms: upper arm down and a little forward and out, forearm forward
        'upperarm01.L': {'aim': v(0.30, -0.95, 0.10 + arms_fwd * 0.2 + crate_h * 0.3)}, 'upperarm01.R': {'aim': v(-0.30, -0.95, 0.10 + arms_fwd * 0.2 + crate_h * 0.3)},
        'lowerarm01.L': {'aim': v(-0.12, 0.10 + crate_h, 1.0)}, 'lowerarm01.R': {'aim': v(0.12, 0.10 + crate_h, 1.0)},
        'wrist.L': {'aim': v(-0.3, 0.05, 1.0), 'twist': -60}, 'wrist.R': {'aim': v(0.3, 0.05, 1.0), 'twist': 60},
        # legs
        'upperleg02.L': {'aim': v(0.03, -1, 0.42 * s)}, 'upperleg02.R': {'aim': v(-0.03, -1, -0.42 * s)},
        'lowerleg01.L': {'aim': v(0.0, -1, 0.10 * s - (0.25 if s < 0 else 0.0))}, 'lowerleg01.R': {'aim': v(0.0, -1, -0.10 * s - (0.25 if s > 0 else 0.0))},
        'foot.L': {'aim': v(0.08, -0.25 - (0.5 if s < 0 else 0), 1)}, 'foot.R': {'aim': v(-0.08, -0.25 - (0.5 if s > 0 else 0), 1)},
    }
    curl(P, 55)
    return P


def curl(P, deg):
    for side, sg in (('L', 1), ('R', -1)):
        for f in range(1, 6):
            for k in (1, 2, 3):
                d = deg * (0.35 if f == 1 else 1.0) * (0.7 if k == 1 else 1.0)
                P[f'finger{f}-{k}.{side}'] = {'curl': (d, [-sg, 0, 0])}


def hand_down(lean=35.0, reach=0.3):
    """Standing in the truck doorway, bending forward to hand a crate down."""
    P = {
        'spine05': {'rot': ([1, 0, 0], lean * 0.45)},
        'spine03': {'rot': ([1, 0, 0], lean * 0.35)},
        'spine01': {'rot': ([1, 0, 0], lean * 0.2)},
        'neck01': {'rot': ([1, 0, 0], 10)},
        'upperarm01.L': {'aim': v(0.25, -0.55, 0.8)}, 'upperarm01.R': {'aim': v(-0.25, -0.55, 0.8)},
        'lowerarm01.L': {'aim': v(-0.15, -0.35, 1.0)}, 'lowerarm01.R': {'aim': v(0.15, -0.35, 1.0)},
        'wrist.L': {'aim': v(-0.3, -0.3, 1.0), 'twist': -70}, 'wrist.R': {'aim': v(0.3, -0.3, 1.0), 'twist': 70},
        'upperleg02.L': {'aim': v(0.1, -1, -0.15)}, 'upperleg02.R': {'aim': v(-0.12, -1, 0.25)},
        'lowerleg01.L': {'aim': v(0.0, -1, -0.32)}, 'lowerleg01.R': {'aim': v(0.0, -1, -0.15)},
        'foot.L': {'aim': v(0.1, -0.25, 1)}, 'foot.R': {'aim': v(-0.1, -0.25, 1)},
    }
    curl(P, 50)
    return P


def receive():
    """On the street, arms raised to take a crate from the truck."""
    P = {
        'spine05': {'rot': ([1, 0, 0], -6)},
        'spine03': {'rot': ([1, 0, 0], -4)},
        'neck01': {'rot': ([1, 0, 0], -14)},
        'upperarm01.L': {'aim': v(0.25, 0.25, 1.0)}, 'upperarm01.R': {'aim': v(-0.25, 0.25, 1.0)},
        'lowerarm01.L': {'aim': v(-0.2, 0.75, 0.75)}, 'lowerarm01.R': {'aim': v(0.2, 0.75, 0.75)},
        'wrist.L': {'aim': v(-0.3, 0.8, 0.5), 'twist': -70}, 'wrist.R': {'aim': v(0.3, 0.8, 0.5), 'twist': 70},
        'upperleg02.L': {'aim': v(0.12, -1, 0.25)}, 'upperleg02.R': {'aim': v(-0.12, -1, -0.12)},
        'lowerleg01.L': {'aim': v(0.0, -1, 0.05)}, 'lowerleg01.R': {'aim': v(0.0, -1, -0.3)},
        'foot.L': {'aim': v(0.12, -0.25, 1)}, 'foot.R': {'aim': v(-0.12, -0.25, 1)},
    }
    curl(P, 45)
    return P


def lookout():
    """Standing guard, one arm out beckoning the crew, head turned hard to his right toward the police."""
    P = {
        'spine05': {'rot': ([0, 1, 0], -8)},
        'spine03': {'rot': ([0, 1, 0], -12)},
        'neck01': {'rot': [([0, 1, 0], -55), ([1, 0, 0], -3)]},
        'upperarm01.L': {'aim': v(0.3, -0.95, 0.05)}, 'upperarm01.R': {'aim': v(-0.25, 0.05, 1.0)},
        'lowerarm01.L': {'aim': v(0.1, -0.95, 0.25)}, 'lowerarm01.R': {'aim': v(-0.1, 0.45, 1.0)},
        'wrist.L': {'aim': v(0.1, -1.0, 0.2)}, 'wrist.R': {'aim': v(-0.05, 0.6, 1.0)},
        'upperleg02.L': {'aim': v(0.12, -1, 0.12)}, 'upperleg02.R': {'aim': v(-0.12, -1, -0.08)},
        'lowerleg01.L': {'aim': v(0.06, -1, 0.0)}, 'lowerleg01.R': {'aim': v(-0.02, -1, -0.12)},
        'foot.L': {'aim': v(0.25, -0.25, 1)}, 'foot.R': {'aim': v(-0.2, -0.25, 1)},
    }
    curl(P, 40)
    return P
