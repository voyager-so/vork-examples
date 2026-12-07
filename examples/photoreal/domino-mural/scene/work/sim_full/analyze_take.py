import json, struct, mmap, pathlib, sys
import numpy as np

vtake_path = pathlib.Path(sys.argv[1])
meta = json.loads(pathlib.Path("course_meta.json").read_text())
N = meta["count"]

fsize = vtake_path.stat().st_size
with vtake_path.open("rb") as f:
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    foff = struct.unpack("<Q", mm[fsize-16:fsize-8])[0]
    footer = json.loads(mm[foff:fsize-16].decode("utf-8"))
    ticks = footer["outputs"]["doms_pieces_0"]

    def get_col(rec, sem):
        for col in rec["columns"]:
            if col["array"]["semantic"] == sem:
                off = col["offset"]
                cnt = col["array"]["count"]
                comp = col["array"]["components"]
                return np.frombuffer(mm, dtype=np.float32, count=cnt*comp, offset=off).reshape(cnt, comp)
        return None

    p0 = get_col(ticks[0], "POSITION").copy()
    fall_t = np.full(N, -1.0, dtype=np.float32)
    peak_v = np.zeros(N, dtype=np.float32)

    for ti in range(0, len(ticks), 4):
        t_sec = ticks[ti]["time"][0] / float(ticks[ti]["time"][1])
        pt = get_col(ticks[ti], "POSITION")
        vt = get_col(ticks[ti], "velocity")
        spd = np.linalg.norm(vt, axis=1)
        np.maximum(peak_v, spd, out=peak_v)
        dy = p0[:, 1] - pt[:, 1]
        d_xz = np.hypot(pt[:, 0] - p0[:, 0], pt[:, 2] - p0[:, 2])
        moved = (fall_t < 0.0) & ((dy > 0.008) | (d_xz > 0.012))
        fall_t[moved] = t_sec
        del pt, vt

    t_end = ticks[-1]["time"][0] / float(ticks[-1]["time"][1])
    pt_end = get_col(ticks[-1], "POSITION")
    dy_end = p0[:, 1] - pt_end[:, 1]
    d_xz_end = np.hypot(pt_end[:, 0] - p0[:, 0], pt_end[:, 2] - p0[:, 2])
    moved = (fall_t < 0.0) & ((dy_end > 0.008) | (d_xz_end > 0.012))
    fall_t[moved] = t_end
    del pt_end
    mm.close()

report = {
    "generation": footer["generation"],
    "size_bytes": fsize,
    "size_gb": round(fsize / 1e9, 3),
    "num_ticks": len(ticks),
    "duration_s": round(t_end, 4),
    "rigid_intervals": len(footer.get("rigid_intervals", [])),
    "total_bodies": N,
    "total_fallen": int(np.sum(fall_t >= 0)),
    "groups": {}
}

print(f"=== MODAL L4 TAKE REPORT: {N} bodies, {fsize/1e9:.3f} GB, {len(ticks)} ticks, gen={footer['generation']} ===")
for k, (i0, i1, cnt) in meta["groups"].items():
    sub = fall_t[i0:i1+1]
    ok = sub[sub >= 0]
    info = {"fallen": int(len(ok)), "total": int(cnt)}
    if len(ok) > 0:
        info["start_s"] = round(float(ok.min()), 3)
        info["end_s"] = round(float(ok.max()), 3)
        print(f"  {k:18s}: {len(ok):5d}/{cnt:5d} fell | start={ok.min():5.2f}s  end={ok.max():5.2f}s")
    else:
        print(f"  {k:18s}:     0/{cnt:5d} fell")
    report["groups"][k] = info

m0, m1, mcnt = meta["groups"]["mural"]
m_rows = meta["mural_rows"]
m_cols = meta["mural_cols"]
cols_ok = 0
failed_cols = []
for c in range(m_cols):
    last_idx = m0 + c * m_rows + (m_rows - 1)
    if fall_t[last_idx] >= 0:
        cols_ok += 1
    else:
        failed_cols.append(c)
report["mural_cols_completed"] = cols_ok
report["mural_cols_failed"] = failed_cols
print(f"\nMURAL COLUMNS COMPLETED: {cols_ok}/{m_cols} (failed={failed_cols[:20]})")
print(f"TOTAL FALLEN: {report['total_fallen']}/{N} ({100.0*report['total_fallen']/N:.2f}%)")

pathlib.Path("take_report.json").write_text(json.dumps(report, indent=2))
np.savez_compressed("fall_events.npz", fall_t=fall_t, peak_v=peak_v, p0=p0)
print("Saved take_report.json and fall_events.npz!")
