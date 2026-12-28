"""将 coupled.py 的两组 CSV 和 NPZ 制作为单文件离线查看器。

执行 python viewer.py，默认写到同目录 viewer.html。仅依赖 NumPy。
保留全部时刻、同刻跳步和全部场节点。用定点时差、ZigZag、变长编码
及 Base64 存储二维场。图表和数值卡片直接来自 CSV，独立于场量压缩。
"""
import base64
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def pack(a, scale):
    v = np.rint(a * scale).astype(np.int64)
    d = np.diff(v, axis=0, prepend=np.zeros_like(v[:1])).ravel()
    u = (2 * d) ^ (d >> 63)
    b = bytearray()
    for n in u.tolist():
        while n > 127:
            b.append(128 | (n & 127))
            n >>= 7
        b.append(n)
    return dict(rows=a.shape[1], cols=a.shape[2], scale=scale,
                data=base64.b64encode(b).decode("ascii"))


def read_case(name):
    with (ROOT / f"{name}.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    cols = {"m": "month", "p": "p10_kPa", "s": "center_mm", "soil": "soil_top_mm",
            "post": "post_max_mm", "xpost": "post_x_m", "fill": "fill_kPa",
            "road": "road_kPa", "car": "traffic_kPa"}
    result = {k: [round(float(r[c]), 8) for r in rows] for k, c in cols.items()}
    result["jump"] = [int(r["stage"] == "after") for r in rows]
    with np.load(ROOT / f"{name}.npz", allow_pickle=False) as data:
        t, jump = data["month"], data["jump"]
        assert np.array_equal(t, result["m"]) and np.array_equal(jump, result["jump"])
        assert t[0] == 0 and t[-1] == 144 and np.all(np.diff(t) >= 0)
        assert np.array_equal(jump[1:], np.diff(t) == 0)
        x, z = data["x"], data["z"]
        assert np.allclose(np.diff(x), x[1] - x[0]) and np.allclose(np.diff(z), z[1] - z[0])
        assert x[0] == 0 and x[-1] == 75 and z[-1] == 20
        pres, soil, surf = (data[k] for k in ("p_kPa", "soil_mm", "surf_mm"))
        assert np.all(np.isfinite(pres)) and np.all(np.isfinite(soil))
        assert len(t) == len(pres) == len(soil) == len(surf)
        assert pres.shape[1:] == (len(z[::2]), len(x[::2]))
        assert soil.shape[1:] == (len(z), len(x))
        ref, = np.flatnonzero((t == 24) & ~jump)
        np.testing.assert_allclose(surf[:, 0], result["s"], atol=1.e-7)
        np.testing.assert_allclose(soil[:, 0, 0], result["soil"], atol=1.e-7)
        np.testing.assert_allclose((surf[ref:] - surf[ref]).max(axis=1),
                                   result["post"][ref:], atol=1.e-7)
        np.testing.assert_allclose([np.interp(10., z[::2], p[:, 0]) for p in pres],
                                   result["p"], atol=1.e-7)
        result["z0"] = float(z[0])
        result["ref"] = int(ref)
        result["pressure"] = pack(pres, 10000 if name == "base" else 1000)
        result["settlement"] = pack(soil, 1000 if name == "base" else 100)
    return result


def main():
    model = {k: read_case(k) for k in ("base", "natural")}
    template = (ROOT / "viewer_template.html").read_text(encoding="utf-8")
    assert template.count("__FIELD_DATA__") == 1
    data = json.dumps(model, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    html = template.replace("__FIELD_DATA__", data)
    output = ROOT / "viewer.html"
    output.write_text(html, encoding="utf-8")
    print(f"{output.name}  {len(html.encode('utf-8')):,} bytes")
    for k, case in model.items():
        print(k, len(case["m"]), "frames;", round(case["post"][-1], 5), "mm")


if __name__ == "__main__":
    main()
