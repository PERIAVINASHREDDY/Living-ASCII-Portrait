import os, json, math
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import numpy as np

IMG_PATH = '/Users/tanyamishra/.gemini/antigravity/brain/3229e26a-3724-4c08-bfe8-8390b86ed4aa/.user_uploaded/media_1795105896878_1684594a.png'
SCRATCH_DIR = '/Users/tanyamishra/.gemini/antigravity/brain/3229e26a-3724-4c08-bfe8-8390b86ed4aa/scratch'
OUT_JS = '/Users/tanyamishra/.gemini/antigravity/scratch/living-ascii-portrait/portrait-data.js'

COLS = 220
ROWS = 92
W, H = 1024, 576
CW = W / COLS
CH = H / ROWS

# Region IDs
R_HAIR = 1
R_FACE = 2
R_EYE_L = 3
R_EYE_R = 4
R_BINDI = 5
R_HAND = 6
R_BODY = 7

# Exact polygon helper
def point_in_poly(x, y, poly):
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-9) + xi):
            inside = not inside
        j = i
    return inside

def dist_to_poly_edges(x, y, poly):
    min_d = 1e9
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        dx, dy = x2 - x1, y2 - y1
        l2 = dx * dx + dy * dy
        if l2 < 1e-9:
            d = math.hypot(x - x1, y - y1)
        else:
            t = max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / l2))
            d = math.hypot(x - (x1 + t * dx), y - (y1 + t * dy))
        if d < min_d:
            min_d = d
    return min_d

# Polygons traced carefully from coord_grid.png & face_grid.png (1024x576)
FACE_POLY = [
    (610, 82), (656, 86), (685, 114), (702, 152), (708, 194),
    (718, 240), (710, 290), (694, 332), (674, 358), (642, 366),
    (615, 354), (588, 326), (566, 295), (540, 250), (534, 212),
    (544, 174), (558, 134), (582, 98)
]

HAND_POLY = [
    (524, 214), (542, 232), (558, 272), (590, 318), (632, 354),
    (678, 362), (704, 398), (702, 452), (674, 512), (642, 576),
    (476, 576), (502, 512), (544, 470), (562, 450), (526, 434),
    (524, 398), (540, 366), (504, 336), (476, 296), (474, 256), (498, 222)
]

LEFT_SHOULDER_POLY = [
    (352, 576), (360, 502), (384, 454), (424, 424), (468, 426),
    (492, 464), (512, 512), (484, 576)
]

RIGHT_SHOULDER_POLY = [
    (800, 326), (852, 312), (918, 332), (976, 384), (1024, 465),
    (1024, 576), (882, 576), (860, 495), (824, 422), (800, 362)
]

CHEST_POLY = [
    (630, 576), (665, 498), (710, 500), (790, 498), (854, 520), (892, 576)
]

# Eye definitions (almond apertures) from face_grid.png:
# Viewer's LEFT eye: x: 548..616 (cx=582, rx=34), y: 196..223 (cy=210, ry=13.5), slight tilt
EYE_L = {'cx': 582.0, 'cy': 210.0, 'rx': 33.5, 'ry': 14.0, 'tilt': -0.06, 'iris_x': 578.0, 'iris_y': 209.0}
# Viewer's RIGHT eye: x: 654..708 (cx=681, rx=27), y: 189..217 (cy=203, ry=13.5), slight tilt
EYE_R = {'cx': 681.0, 'cy': 203.0, 'rx': 27.5, 'ry': 14.0, 'tilt': -0.10, 'iris_x': 677.0, 'iris_y': 202.0}

# Bindi
BINDI = {'cx': 642.0, 'cy': 168.0, 'rx': 5.5, 'ry': 9.5}

def eye_local_coords(x, y, eye):
    dx = x - eye['cx']
    dy = y - eye['cy']
    ct, st = math.cos(eye['tilt']), math.sin(eye['tilt'])
    rx_p = dx * ct + dy * st
    ry_p = -dx * st + dy * ct
    u = rx_p / eye['rx']
    v = ry_p / eye['ry']
    # Almond shape boundary: |v| <= (1 - u^2)^0.72
    if abs(u) >= 1.0:
        return None
    max_v = (1.0 - u * u) ** 0.70
    if abs(v) <= max_v:
        # Normalize v to [-1, 1] inside almond vertical span
        return (u, v / (max_v + 1e-6), max_v)
    return None

img = Image.open(IMG_PATH).convert('L')
smooth = img.filter(ImageFilter.GaussianBlur(radius=1.7))
raw_arr = np.array(img, dtype=float)
sm_arr = np.array(smooth, dtype=float)

# Rich ASCII density ramp matching reference aesthetic
RAMP = " .,:;-~=+*!?#%@08&$"

cells = []
mask_img = Image.open(IMG_PATH).convert('RGB')
mdraw = ImageDraw.Draw(mask_img)

# Preview render
prev = Image.new('RGB', (1280, 720), (0, 0, 0))
pdraw = ImageDraw.Draw(prev)
try:
    font = ImageFont.truetype('/System/Library/Fonts/Menlo.ttc', int(720 / ROWS * 1.08))
except Exception:
    font = ImageFont.load_default()
sx_p, sy_p = 1280 / COLS, 720 / ROWS

# Compute eyelid baseline luminance from forehead/brow skin right above each eye
def sample_val(x, y):
    c = min(COLS - 1, max(0, int(x / CW)))
    r = min(ROWS - 1, max(0, int(y / CH)))
    y0, y1 = int(r * CH), max(int(r * CH) + 1, int((r + 1) * CH))
    x0, x1 = int(c * CW), max(int(c * CW) + 1, int((c + 1) * CW))
    return 0.52 * sm_arr[y0:y1, x0:x1].mean() + 0.48 * raw_arr[y0:y1, x0:x1].mean()

region_counts = {1:0, 2:0, 3:0, 4:0, 5:0, 6:0, 7:0}

for r in range(ROWS):
    y0, y1 = int(r * CH), max(int(r * CH) + 1, int((r + 1) * CH))
    cy = (r + 0.5) * CH
    for c in range(COLS):
        x0, x1 = int(c * CW), max(int(c * CW) + 1, int((c + 1) * CW))
        cx = (c + 0.5) * CW

        val_sm = sm_arr[y0:y1, x0:x1].mean()
        val_raw = raw_arr[y0:y1, x0:x1].mean()
        val_p90 = np.percentile(raw_arr[y0:y1, x0:x1], 90)
        raw_v = 0.50 * val_sm + 0.35 * val_raw + 0.15 * val_p90

        # Check eye sockets first
        el = eye_local_coords(cx, cy, EYE_L)
        er = eye_local_coords(cx, cy, EYE_R)

        # Check bindi
        bd = ((cx - BINDI['cx']) / BINDI['rx']) ** 2 + ((cy - BINDI['cy']) / BINDI['ry']) ** 2

        region = R_HAIR
        extra = {}

        if el is not None:
            region = R_EYE_L
            extra = {'u': round(el[0], 3), 'v': round(el[1], 3), 'mv': round(el[2], 3)}
        elif er is not None:
            region = R_EYE_R
            extra = {'u': round(er[0], 3), 'v': round(er[1], 3), 'mv': round(er[2], 3)}
        elif bd <= 1.0:
            region = R_BINDI
        elif point_in_poly(cx, cy, HAND_POLY):
            region = R_HAND
        elif point_in_poly(cx, cy, FACE_POLY):
            region = R_FACE
        elif point_in_poly(cx, cy, LEFT_SHOULDER_POLY) or point_in_poly(cx, cy, RIGHT_SHOULDER_POLY) or point_in_poly(cx, cy, CHEST_POLY):
            region = R_BODY
        else:
            region = R_HAIR

        # Region-specific tone shaping
        if region == R_HAIR:
            # Give delicate silver hair strands slightly richer luminance so flowing waves shine cleanly
            v = max(0.0, (raw_v - 4.0) * 1.48)
            v = min(255.0, (v / 255.0) ** 0.84 * 255.0) if v > 0 else 0.0
            threshold = 10.5
        elif region in (R_EYE_L, R_EYE_R):
            # Include EVERY cell inside the eye socket so blinking/tracking can animate dark pupils seamlessly!
            v = min(255.0, max(0.0, (raw_v - 6.0) * 1.34))
            threshold = -1.0  # Keep all eye cells
        elif region == R_BINDI:
            # Preserve the iconic crisp dark bindi!
            v = min(255.0, max(0.0, (raw_v - 18.0) * 0.9))
            threshold = 28.0
        else:
            v = min(255.0, max(0.0, (raw_v - 6.0) * 1.32))
            threshold = 12.0

        if v < threshold:
            continue

        # Hair metadata: strand ID, zone, and anchor weight (0 near scalp/face, 1 on free-flowing cascade)
        hw = 0.0
        hs = 0
        hz = 0
        if region == R_HAIR:
            # Distance from face/head anchor
            d_face = dist_to_poly_edges(cx, cy, FACE_POLY)
            # Crown anchor near top parting (x: 560..640, y: 15..85)
            d_top_root = math.hypot((cx - 605) * 0.6, max(0.0, cy - 38))
            # Hair weight grows smoothly with distance from face AND vertically downward
            w_dist = min(1.0, d_face / 85.0)
            w_vert = min(1.0, max(0.0, (cy - 22.0) / 240.0))
            hw = max(0.08, min(1.0, 0.25 * w_dist + 0.75 * (w_dist ** 0.65) * (0.38 + 0.62 * w_vert)))
            # Extra freedom near the very bottom ends & outer left cascade
            if cy > 340:
                hw = min(1.0, hw * 1.18)

            # Determine hair zone:
            # 0 = top crown, 1 = left long cascade, 2 = right cascade, 3 = left shoulder strands, 4 = right shoulder/neck strands
            if cy < 95 and 460 < cx < 710:
                hz = 0
                hs = int((cx - 460) / 32) % 8
            elif cx <= 575:
                if cy > 350 and cx > 340:
                    hz = 3  # Left shoulder-adjacent strands
                else:
                    hz = 1  # Long sweeping left cascade
                # Curved strand grouping following the natural S-wave of her left hair
                wave_shift = math.sin(cy * 0.014) * 28.0
                hs = int(((cx + wave_shift) - 280) / 34.0) % 10
            else:
                if cy > 300:
                    hz = 4  # Right shoulder/neck strands
                else:
                    hz = 2  # Right cascade
                wave_shift = math.sin(cy * 0.016 + 1.2) * 20.0
                hs = (10 + int(((cx - 650) + wave_shift) / 28.0)) % 16

            # Outer edge flag (useful for occasional drifting stray hair characters!)
            # Check if neighbor 2 cells outward is dark
            outer_c = max(0, c - 2) if cx < 610 else min(COLS - 1, c + 2)
            ox0, ox1 = int(outer_c * CW), int((outer_c + 1) * CW)
            is_edge = 1 if sm_arr[y0:y1, ox0:ox1].mean() < 8.0 and cy > 45 else 0
            extra['edge'] = is_edge

        idx = 0 if v < 10 else min(len(RAMP) - 1, max(1, int((v / 255.0) ** 0.90 * (len(RAMP) - 1))))
        lum = int(min(255, 0 if v < 10 else (50 + v * 0.82)))

        # Pack compactly: [c, r, idx, lum, region, hw_int(0..100), hs, hz, u_or_edge, v_or_0]
        if region in (R_EYE_L, R_EYE_R):
            u_int = int(round(extra['u'] * 100))
            v_int = int(round(extra['v'] * 100))
        else:
            u_int = extra.get('edge', 0)
            v_int = 0

        cells.append([c, r, idx, lum, region, int(round(hw * 100)), hs, hz, u_int, v_int])
        region_counts[region] += 1

        # Draw preview
        if idx > 0:
            pdraw.text((c * sx_p, r * sy_p), RAMP[idx], fill=(lum, lum, lum), font=font)

        # Draw mask overlay color
        colors = {
            R_HAIR: (40, 140, 255) if hz in (0, 1, 2) else (0, 220, 220),
            R_FACE: (255, 200, 80),
            R_EYE_L: (80, 255, 110),
            R_EYE_R: (80, 255, 110),
            R_BINDI: (255, 40, 80),
            R_HAND: (230, 110, 255),
            R_BODY: (170, 170, 170),
        }
        col_rgb = colors[region]
        if idx > 0 or region in (R_EYE_L, R_EYE_R):
            mdraw.rectangle([x0, y0, x0 + 3, y0 + 4], fill=col_rgb)

# Save diagnostic images
prev.save(os.path.join(SCRATCH_DIR, 'ascii_preview_tuned.png'))
mask_img.save(os.path.join(SCRATCH_DIR, 'mask_preview.png'))

# Write portrait-data.js
payload = {
    'cols': COLS,
    'rows': ROWS,
    'srcW': W,
    'srcH': H,
    'ramp': RAMP,
    'faceCenter': [622 / W, 222 / H],
    'eyes': {
        'left': {'cx': EYE_L['cx'] / W, 'cy': EYE_L['cy'] / H, 'rx': EYE_L['rx'] / W, 'ry': EYE_L['ry'] / H},
        'right': {'cx': EYE_R['cx'] / W, 'cy': EYE_R['cy'] / H, 'rx': EYE_R['rx'] / W, 'ry': EYE_R['ry'] / H},
    },
    'cells': cells
}

with open(OUT_JS, 'w') as f:
    f.write('// Auto-generated from reference ASCII portrait (220x92 grid)\n')
    f.write('window.PORTRAIT_DATA = ')
    json.dump(payload, f, separators=(',', ':'))
    f.write(';\n')

print('Total cells exported:', len(cells))
print('Region breakdown:', region_counts)
print('JS size (KB):', round(os.path.getsize(OUT_JS) / 1024, 1))
