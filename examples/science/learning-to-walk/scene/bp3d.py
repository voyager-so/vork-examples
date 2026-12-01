"""Read BodyParts3D element meshes (OBJ, millimetres; x to the subject's left, y to the back, z up)."""
import collections
import os
import re

import numpy as np


def read_obj(path):
    name, V, F = None, [], []
    for line in open(path, errors="replace"):
        if line.startswith("v "):
            V.append(line.split()[1:4])
        elif line.startswith("f "):
            idx = [int(t.split("/")[0]) for t in line.split()[1:]]
            for k in range(1, len(idx) - 1):
                F.append([idx[0], idx[k], idx[k + 1]])
        elif line.startswith("# English name"):
            name = line.split(":", 1)[1].strip()
    return name, np.asarray(V, np.float64) * 1e-3, np.asarray(F, np.int64) - 1


def element_table(root):
    table = collections.defaultdict(list)
    names = {}
    for line in open(os.path.join(root, "isa_element_parts.txt"), encoding="utf-8", errors="replace").read().splitlines()[1:]:
        c, n, f = line.split("\t")
        table[c].append(f)
        names[n.lower()] = c
    return table, names


def load(root, concept_names):
    """Returns {file id: (english name, V metres, F)} for every element of the named concepts."""
    table, names = element_table(root)
    out = {}
    for cn in concept_names:
        for f in table[names[cn.lower()]]:
            if f not in out:
                out[f] = read_obj(os.path.join(root, "meshes", "isa_BP3D_4.0_obj_99", f + ".obj"))
    return out
