"""运行 python sixviews_config.py，浏览器会自动打开六视图。"""
import argparse
import json
import math
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

try:
    import numpy as np
except ImportError:
    raise SystemExit("缺少 NumPy。请先运行 python -m pip install numpy。")

# ===== 在这里改参数，保存后重启脚本 =====
# 高斯标准差。X/Y/Z 单位为米，T 单位为小时。0 表示该轴直接落格。
# 页面打开时的默认时窗和步长。浏览期间可在页面覆盖。
WINDOW_MINUTES = 24 * 60
STEP_MINUTES = 24 * 60
SIGMA = {"X": 45.0, "Y": 30.0, "Z": 20.0, "T": 0.0}
KERNEL_CUTOFF = 3.0
EVALUATION_WINDOWS = 8
BACKGROUND_FRACTION = 0.01
HIGH_ENERGY_J = 100_000
SSIM_BLOCK = 8
# None 使用各图当前窗口峰值；跨窗对照可指定固定正数上限。
COLOR_LIMITS = {"count": None, "energy": None}
# =====================================

VIEWS = {"XY": ("X", "Y"), "XZ": ("X", "Z"), "YZ": ("Y", "Z"),
         "TX": ("T", "X"), "TY": ("T", "Y"), "TZ": ("T", "Z")}
CHANNELS = ("count", "energy")
AXIS = {axis: i for i, axis in enumerate("TXYZ")}
HTML = Path(__file__).with_name("sixviews6_2.html")
MAX_CELLS = 3_000_000


def find_bin(edges, value):
    return int(np.clip(np.searchsorted(edges, value, side="right") - 1, 0, len(edges) - 2))


def kernel(edges, center, sigma, upper):
    if sigma == 0:
        return np.array([find_bin(edges, center)]), np.ones(1)
    lo = max(edges[0], center - KERNEL_CUTOFF * sigma)
    hi = min(upper, center + KERNEL_CUTOFF * sigma)
    indices = np.arange(find_bin(edges, lo), find_bin(edges, hi) + 1)
    left = np.maximum(edges[indices], lo)
    right = np.minimum(edges[indices + 1], hi)
    scale = math.sqrt(2) * sigma
    mass = np.array([(math.erf((b - center) / scale) - math.erf((a - center) / scale)) / 2
                     for a, b in zip(left, right)])
    keep = mass > 0
    if not keep.any():
        return np.array([find_bin(edges, center)]), np.ones(1)
    return indices[keep], mass[keep] / mass[keep].sum()


def inside_ring(x, y, ring):
    inside = np.zeros_like(x, dtype=bool)
    for (a, b), (c, d) in zip(ring, ring[1:] + ring[:1]):
        if b != d:
            inside ^= ((b > y) != (d > y)) & (x < (c - a) * (y - b) / (d - b) + a)
    return inside


def domain_mask(edges, features):
    def centers(axis):
        e = edges[axis]
        return (e[:-1] + e[1:]) / 2

    x, y = np.meshgrid(centers("X"), centers("Y"))
    mask = np.zeros_like(x, dtype=bool)
    for feature in features:
        geometry = feature["geometry"]
        polygons = [geometry["coordinates"]] if geometry["type"] == "Polygon" else geometry["coordinates"]
        for outer, *holes in polygons:
            region = inside_ring(x, y, outer)
            for hole in holes:
                region &= ~inside_ring(x, y, hole)
            mask |= region
    return mask


def window_fields(sample, edges, mask):
    """返回每个视图的原始和平滑二维数组，通道顺序是计数、能量。"""
    raw = {name: np.zeros((2, len(edges[y]) - 1, len(edges[x]) - 1))
           for name, (x, y) in VIEWS.items()}
    smooth = {name: np.zeros_like(grid) for name, grid in raw.items()}
    missing = 0
    for *coords, energy in sample["points"]:
        missing += energy is None
        mark = np.array([1.0, 0.0 if energy is None else energy])[:, None, None]
        own = {axis: find_bin(edges[axis], coords[AXIS[axis]]) for axis in AXIS}
        parts = {axis: kernel(edges[axis], coords[AXIS[axis]], SIGMA[axis],
                              (sample["end"] - sample["start"]) / 60 if axis == "T" else edges[axis][-1])
                 for axis in AXIS}
        ix, wx = parts["X"]
        iy, wy = parts["Y"]
        allowed = mask[np.ix_(iy, ix)]
        allowed |= (iy[:, None] == own["Y"]) & (ix[None, :] == own["X"])
        xy = np.outer(wy, wx) * allowed
        if xy.sum() == 0:
            ix, iy = np.array([own["X"]]), np.array([own["Y"]])
            xy = np.ones((1, 1))
        else:
            xy /= xy.sum()
        parts["X"], parts["Y"] = (ix, xy.sum(axis=0)), (iy, xy.sum(axis=1))
        for name, (x, y) in VIEWS.items():
            raw[name][:, own[y], own[x]] += mark[:, 0, 0]
            xi, w_x = parts[x]
            yi, w_y = parts[y]
            mass = xy if name == "XY" else np.outer(w_y, w_x)
            smooth[name][:, yi[:, None], xi] += mark * mass
    return raw, smooth, missing


def number(value):
    return float(f"{value:.7g}") if value is not None and math.isfinite(value) else None


def block_ssim(a, b):
    peak = max(a.max(), b.max())
    if peak == 0:
        return None
    a, b = np.log1p(a) / np.log1p(peak), np.log1p(b) / np.log1p(peak)
    scores = []
    for y in range(0, a.shape[0], SSIM_BLOCK):
        for x in range(0, a.shape[1], SSIM_BLOCK):
            u, v = (m[y:y + SSIM_BLOCK, x:x + SSIM_BLOCK] for m in (a, b))
            if not (u.any() or v.any()):
                continue
            mu, mv = u.mean(), v.mean()
            cov = np.mean((u - mu) * (v - mv))
            scores.append((2 * mu * mv + .0001) * (2 * cov + .0009) /
                          ((mu**2 + mv**2 + .0001) * (u.var() + v.var() + .0009)))
    return number(np.mean(scores)) if scores else None


def fidelity(a, b):
    obs, pred = a.sum(), b.sum()
    divergence = None
    if obs > 0 and pred > 0:
        p, q = a / obs, b / pred
        mid = (p + q) / 2
        divergence = sum(np.sum(r[r > 0] * np.log2(r[r > 0] / mid[r > 0])) for r in (p, q)) / 2

    def spatial_shape(grid, mass):
        if mass == 0:
            return {"normalizedTV": None, "effectiveCells": None}
        norm = grid / mass
        return {"normalizedTV": number(sum(np.abs(np.diff(norm, axis=k)).sum() for k in (0, 1))),
                "effectiveCells": number(1 / np.square(norm).sum())}

    return {"observedTotal": number(obs), "smoothedTotal": number(pred),
            "relativeTotalBias": number((pred - obs) / obs) if obs else None,
            "relativeL1": number(np.abs(a - b).sum() / obs) if obs else None,
            "rmsePerCell": number(np.sqrt(np.square(a - b).mean())),
            "jsDivergenceBits": number(divergence), "activeBlockLogSSIM": block_ssim(a, b),
            "rawShape": spatial_shape(a, obs), "smoothShape": spatial_shape(b, pred)}


def future_scores(samples, fields, edges, name, channel):
    last_end = -1
    windows = high_events = 0
    weight = 0.0
    loss = np.zeros(2)
    high_loss = np.zeros(2)
    x, y = VIEWS[name]
    for j, target in enumerate(samples):
        if not target["complete"] or target["start"] < last_end:
            continue
        i = next((i for i in range(j - 1, -1, -1)
                  if samples[i]["complete"] and samples[i]["end"] <= target["start"]), None)
        if i is None:
            continue
        windows += 1
        last_end = target["end"]
        if not target["points"]:
            continue
        points = np.array(target["points"], dtype=float)
        indices = [np.clip(np.searchsorted(edges[a], points[:, AXIS[a]], side="right") - 1,
                           0, len(edges[a]) - 2) for a in (y, x)]
        energies = np.nan_to_num(points[:, 4], nan=0)
        weights = np.ones(len(points)) if channel == 0 else energies
        high = energies >= HIGH_ENERGY_J
        high_events += int(high.sum())
        weight += weights.sum()
        for k, collection in enumerate(fields[i][:2]):
            grid = collection[name][channel]
            mass = grid.sum()
            probs = np.full(len(points), 1 / grid.size)
            if mass > 0:
                probs = (1 - BACKGROUND_FRACTION) * grid[tuple(indices)] / mass + BACKGROUND_FRACTION / grid.size
            nll = -np.log(probs)
            loss[k] += np.dot(nll, weights)
            high_loss[k] += nll[high].sum()
    return {"nonoverlapTargetWindows": windows, "targetWeight": number(weight), "highEvents": high_events,
            "rawLogLoss": number(loss[0] / weight) if weight else None,
            "smoothLogLoss": number(loss[1] / weight) if weight else None,
            "gain": number((loss[0] - loss[1]) / weight) if weight else None,
            "highEventGain": number((high_loss[0] - high_loss[1]) / high_events) if high_events else None}


def evaluate(samples, fields, edges):
    raw, smooth, missing = fields[-1]
    return {
        "fidelity": {name: {**{c: fidelity(raw[name][k], smooth[name][k])
                                 for k, c in enumerate(CHANNELS)}, "missingEnergyEvents": missing}
                     for name in VIEWS},
        "future": {name: {c: future_scores(samples, fields, edges, name, k)
                           for k, c in enumerate(CHANNELS)} for name in ("XY", "XZ", "YZ")},
        "notes": ["同窗保真度只比较当前窗。SSIM 使用 log1p 和非空分块。",
                  "未来评分使用时间不重叠的历史与目标窗，正增益表示平滑持久性基线较好。未训练模型。",
                  "未来评分仅评价给定事件发生时的位置，零事件窗不贡献位置分数。"]
    }


class Handler(BaseHTTPRequestHandler):
    def send_bytes(self, body, content_type, status=200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, value, status=200):
        self.send_bytes(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode(),
                        "application/json; charset=utf-8", status)

    def do_GET(self):
        if self.path in ("/", "/sixviews6_2.html"):
            self.send_bytes(self.server.page, "text/html; charset=utf-8")
        elif self.path == "/api/config":
            self.send_json({"spatial": [SIGMA[a] for a in "XYZ"], "temporal": SIGMA["T"],
                            "evaluationWindows": EVALUATION_WINDOWS, "scales": COLOR_LIMITS,
                            "windowMinutes": WINDOW_MINUTES, "stepMinutes": STEP_MINUTES, "maxCells": MAX_CELLS})
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/api/run":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 30_000_000 or self.headers.get_content_type() != "application/json":
                raise ValueError("请求过大或格式错误。")
            data = json.loads(self.rfile.read(length))
            samples = data["samples"]
            edges = {a: np.array(data["edges"][a], dtype=float) for a in AXIS}
            if not 1 <= len(samples) <= EVALUATION_WINDOWS:
                raise ValueError("评价窗口数超出配置。")
            if any(e.ndim != 1 or len(e) < 2 or not np.isfinite(e).all()
                   or (np.diff(e) <= 0).any() for e in edges.values()):
                raise ValueError("网格边界无效。")
            cells = sum((len(edges[x]) - 1) * (len(edges[y]) - 1) for x, y in VIEWS.values())
            if cells * len(samples) > MAX_CELLS:
                raise ValueError("网格过大，请在 Python 中减少评价窗数，或在页面缩短浏览时窗。")
            mask = domain_mask(edges, self.server.polygons)
            fields = [window_fields(sample, edges, mask) for sample in samples]
            views = {name: {c: grid[k].ravel().tolist() for k, c in enumerate(CHANNELS)}
                     for name, grid in fields[-1][1].items()}
            result = {"views": views}
            if data["evaluate"]:
                result["report"] = evaluate(samples, fields, edges)
            self.send_json(result)
        except (BrokenPipeError, ConnectionResetError):
            return
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            try:
                self.send_json({"error": str(exc)}, 400)
            except (BrokenPipeError, ConnectionResetError):
                pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=0, help="默认自动选择可用端口")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if (not all(math.isfinite(v) and v >= 0 for v in SIGMA.values())
            or not math.isfinite(KERNEL_CUTOFF) or KERNEL_CUTOFF <= 0
            or not 0 < BACKGROUND_FRACTION <= 1 or not 1 <= EVALUATION_WINDOWS <= 16
            or SSIM_BLOCK < 1 or not all(v is None or (math.isfinite(v) and v > 0) for v in COLOR_LIMITS.values())):
        parser.error("配置无效。检查带宽、评价窗数、背景比例、色标和 SSIM 分块。")
    if not HTML.is_file():
        parser.error(f"请将 {HTML.name} 与此脚本放在同一目录。")
    page = HTML.read_text(encoding="utf-8")
    catalog, _ = json.JSONDecoder().raw_decode(page.split("const D=", 1)[1].lstrip())
    if any(type(v) is not int or not 1 <= v <= len(catalog["calendar"]) * 1440
           for v in (WINDOW_MINUTES, STEP_MINUTES)):
        parser.error("时窗与步长须为正整数分钟，且不超过目录长度。")
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.page = page.encode()
        server.polygons = catalog["polygons"]
        url = f"http://127.0.0.1:{server.server_port}/sixviews6_2.html"
        print(f"六视图已启动：{url}\n修改参数后请按 Ctrl+C 停止，再重新运行。", flush=True)
        if not args.no_browser:
            threading.Timer(0.2, webbrowser.open, args=(url,)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
