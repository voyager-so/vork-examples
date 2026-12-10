"""Assemble the movement: all parts, their materials and the scene nodes that carry them."""
import numpy as np

from . import design as D, materials, springs
from . import parts_train, parts_escapement, parts_plate, parts_power, parts_exterior, parts_auto


def build_parts():
    g = D.escapement_geometry()
    parts, info = [], {'escapement': g}
    train, ratio = parts_train.train_parts()
    parts += train
    info['train_ratio'] = ratio
    parts += parts_escapement.escape_parts(g) + parts_escapement.fork_parts(g) + parts_escapement.balance_parts(g)
    plate, plate_info = parts_plate.plate_parts(g)
    parts += plate
    parts += parts_power.barrel_parts()
    ms, a_ref = parts_power.mainspring_part()
    parts.append(ms)
    parts += parts_auto.bridle_part()
    info['mainspring_ref'] = a_ref
    parts += parts_power.winding_parts()
    click, click_info = parts_power.click_parts()
    parts += click
    info['click'] = click_info
    parts += parts_power.stem_parts()
    hs, hs_info = parts_power.hairspring_part()
    parts.append(hs)
    info['hairspring'] = hs_info
    reg, reg_info = parts_power.regulator_parts(hs_info)
    parts += reg
    info['regulator'] = reg_info
    auto_parts, auto_info = parts_auto.auto_parts()
    parts += auto_parts
    info['lever'] = auto_info
    parts += parts_exterior.exterior_parts()
    return parts, info


def spring_materials(info):
    """Materials that deform geometry; their animated inputs are named in the comments."""
    L = D.mainspring_design()['length_mm']
    ms = D.MAINSPRING
    hs_inputs = {'theta': 0.0, 'theta_max': float(parts_power.THETA_MAX),
                 'r0': {'attribute': '_HR0'}, 'r1': {'attribute': '_HR1'},
                 'p0': {'attribute': '_HP0'}, 'p1': {'attribute': '_HP1'}}
    ms_inputs = {'wound': float(info['mainspring_ref']), 'length': float(L), 'thickness': ms['thickness'],
                 'barrel_radius': D.spring_radius(), 'arbor_radius': ms['arbor_radius'],
                 'bridge': springs.MAINSPRING_BRIDGE, 'sl': {'attribute': '_MS'}}
    n = info['click']['spring_normal']
    bend_inputs = {'deflection': 0.0, 'direction': [float(n[0]), float(n[1])], 'u': {'attribute': '_BEND'}}
    return {
        'blued_spring': {'program': 'hairspring', 'inputs': dict(hs_inputs, roughness=0.14)},        # theta
        'blued_spring_edge': {'program': 'hairspring', 'inputs': dict(hs_inputs, roughness=0.22)},
        'mainspring': {'program': 'mainspring', 'inputs': dict(ms_inputs, roughness=0.22)},        # wound
        'mainspring_edge': {'program': 'mainspring', 'inputs': dict(ms_inputs, roughness=0.30)},
    }, {'click_spring': {'program': 'bend', 'inputs': bend_inputs}}
