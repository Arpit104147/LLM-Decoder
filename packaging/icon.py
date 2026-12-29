"""The LLM Decoder logo: a token passing up through the layers of a model. One list of shapes, written both as SVG
and as PNG (drawn with NumPy, so no image library is needed).  python icon.py <out.svg> <out.png>"""
import struct
import sys
import zlib

import numpy as np

SIZE = 256
AMBER, GLOW, BACK_TOP, BACK_BOTTOM = "#ffb020", "#ffd57a", "#1b2440", "#0b0f1d"
# each slab: (centre y, top face, left side, right side), lowest first
SLABS = [(178, "#2f6fd6", "#1b4389", "#234f9f"), (131, "#3f97ee", "#2563b0", "#2b72c6"), (84, "#6cc4ff", "#3987cc", "#47a0e6")]
W, H, T = 84, 30, 17                                   # half width, half height of the top face, slab thickness


def shapes():
    out = [("back",), ("line", 128, 236, 128, 178, 11, AMBER), ("dot", 128, 234, 12, AMBER)]
    for n, (y, top, left, right) in enumerate(SLABS):
        out += [("poly", [(128 - W, y), (128, y + H), (128, y + H + T), (128 - W, y + T)], left),
                ("poly", [(128, y + H), (128 + W, y), (128 + W, y + T), (128, y + H + T)], right),
                ("poly", [(128 - W, y), (128, y - H), (128 + W, y), (128, y + H)], top)]
        above = SLABS[n + 1][0] if n + 1 < len(SLABS) else None
        out += [("line", 128, y, 128, (above + H + T) if above is not None else 38, 11, AMBER), ("dot", 128, y, 9, GLOW)]
    return out + [("dot", 128, 34, 22, AMBER), ("dot", 128, 34, 10, "#fff3d6")]


def svg():
    body = []
    for s in shapes():
        if s[0] == "back":
            body.append(f'<defs><linearGradient id="g" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{BACK_TOP}"/>'
                        f'<stop offset="1" stop-color="{BACK_BOTTOM}"/></linearGradient></defs>'
                        f'<rect x="4" y="4" width="248" height="248" rx="54" fill="url(#g)"/>')
        elif s[0] == "poly":
            body.append(f'<polygon points="{" ".join(f"{x},{y}" for x, y in s[1])}" fill="{s[2]}"/>')
        elif s[0] == "line":
            body.append(f'<line x1="{s[1]}" y1="{s[2]}" x2="{s[3]}" y2="{s[4]}" stroke="{s[6]}" stroke-width="{s[5]}" stroke-linecap="round"/>')
        else:
            body.append(f'<circle cx="{s[1]}" cy="{s[2]}" r="{s[3]}" fill="{s[4]}"/>')
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {SIZE} {SIZE}">{"".join(body)}</svg>\n'


def png(scale=4):
    n = SIZE * scale
    y, x = (np.mgrid[0:n, 0:n] + 0.5) / scale
    img = np.zeros((n, n, 4))
    rgb = lambda c: np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)], float)

    def paint(mask, colour):
        img[mask, :3] = colour if np.ndim(colour) == 1 else colour[mask]
        img[mask, 3] = 255

    def segment(x1, y1, x2, y2):
        dx, dy = x2 - x1, y2 - y1
        t = np.clip(((x - x1) * dx + (y - y1) * dy) / max(dx * dx + dy * dy, 1e-9), 0, 1)
        return np.hypot(x - x1 - t * dx, y - y1 - t * dy)

    for s in shapes():
        if s[0] == "back":
            qx, qy = np.maximum(np.abs(x - 128) - (124 - 54), 0), np.maximum(np.abs(y - 128) - (124 - 54), 0)
            t = np.clip((y - 4) / 248, 0, 1)[..., None]
            paint(np.hypot(qx, qy) <= 54, rgb(BACK_TOP) * (1 - t) + rgb(BACK_BOTTOM) * t)
        elif s[0] == "poly":
            pts, inside = s[1], np.zeros(x.shape, bool)
            for (ax, ay), (bx, by) in zip(pts, pts[1:] + pts[:1]):
                if ay != by:
                    inside ^= ((ay > y) != (by > y)) & (x < (bx - ax) * (y - ay) / (by - ay) + ax)
            paint(inside, rgb(s[2]))
        elif s[0] == "line":
            paint(segment(*s[1:5]) <= s[5] / 2, rgb(s[6]))
        else:
            paint(np.hypot(x - s[1], y - s[2]) <= s[3], rgb(s[4]))
    a = img[..., 3:] / 255
    img[..., :3] *= a
    small = img.reshape(SIZE, scale, SIZE, scale, 4).mean((1, 3))
    small[..., :3] /= np.maximum(small[..., 3:] / 255, 1e-9)
    data = np.clip(small + 0.5, 0, 255).astype(np.uint8)
    raw = b"".join(b"\x00" + data[r].tobytes() for r in range(SIZE))
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", SIZE, SIZE, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


if __name__ == "__main__":
    open(sys.argv[1], "w").write(svg())
    open(sys.argv[2], "wb").write(png())
