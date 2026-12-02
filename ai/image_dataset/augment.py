"""
ページの画像を「それらしく」崩す。正解ブロックの bbox も同じように動かす。

崩し方（style）は3通り:
  - clean:      何もしない（PDFをそのまま画像にしたもの）
  - screenshot: PDFビューアの画面のスクリーンショット風。ページの一部だけを切り出す、ダークモード、背景色、
                ビューアの背景（ページの周りの灰色など）と枠、画面の解像度への縮小、ときどきJPEG（送ったときの圧縮）
  - photo:      紙をスマホで撮った写真風。紙の色、紙のたわみ（行が弓なりに曲がる）、傾きと斜めから撮った台形のゆがみ、
                明るさのむら、手やスマホの影、光の反射、色かぶり、ピンぼけ・手ぶれ、ノイズ、スマホのシャープ処理、JPEG。
                紙いっぱいに撮った想定で、周りに机は写さない（ページの外は紙の色で埋める）。
                既定では作らない（build の --styles で指定すれば作れる）

どれをどのくらい崩したかは params に記録する（正解のIRの params に入る）。
傾け・ゆがみ・たわみでは、bbox の四隅（たわみでは上下の辺の何点か）を同じ変換で動かし、それを囲む軸に平行な四角を
新しい bbox にする（文字の周りに余白が増える。傾きが大きいほど増える）。
"""

import random
from dataclasses import dataclass, field

import cv2
import numpy as np

Bbox = tuple[float, float, float, float]

STYLES = ["clean", "screenshot", "photo"]

# ダークモードの背景色と文字色（エディタやビューアでよくある色の範囲）
DARK_BACKGROUNDS = [(30, 30, 30), (40, 42, 54), (24, 26, 27), (45, 45, 48), (0, 0, 0)]
DARK_FOREGROUNDS = [(230, 230, 230), (212, 212, 212), (248, 248, 242), (200, 200, 200)]
# 明るい背景（セピアのビューア・薄い灰色・紙の色）
LIGHT_BACKGROUNDS = [(250, 244, 230), (244, 244, 244), (238, 236, 225), (255, 253, 245), (232, 236, 240)]
# PDFビューアで、ページの周りに見える背景（暗い灰色・明るい灰色・白に近い灰色）
VIEWER_BACKGROUNDS = [(82, 86, 89), (64, 64, 64), (50, 54, 57), (128, 128, 128), (204, 204, 204), (230, 230, 230), (240, 240, 240)]


@dataclass
class Augmented:
    image: np.ndarray  # 高さ × 幅 × RGB の uint8
    boxes: list[Bbox]  # 残したブロックの bbox（px）
    keep: list[int]  # 残したブロックの、元の並びでの番号（切り出しで外れたブロックは入らない）
    params: dict = field(default_factory=dict)  # どう崩したか
    jpeg_quality: int | None = None  # JPEGで保存するときの品質。None ならPNGで保存する


# ---- 部品（それぞれ単体でテストできるように、乱数は外から渡す） ----


def clip_boxes(boxes: np.ndarray, width: int, height: int) -> np.ndarray:
    out = boxes.copy()
    out[:, [0, 2]] = out[:, [0, 2]].clip(0, width)
    out[:, [1, 3]] = out[:, [1, 3]].clip(0, height)
    return out


def gaps(boxes: np.ndarray, height: float) -> list[float]:
    """どのブロックにもかからない高さ（切り出しの上端・下端に使える位置）。ページの上端・下端と、ブロックの間の真ん中"""
    intervals = sorted((float(y0), float(y1)) for _, y0, _, y1 in boxes)
    cuts = [0.0]
    covered = 0.0
    for y0, y1 in intervals:
        if y0 > covered:
            cuts.append((covered + y0) / 2)
        covered = max(covered, y1)
    cuts.append(float(height))
    return sorted(set(cuts))


def crop(image: np.ndarray, boxes: np.ndarray, rng: random.Random, min_share: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """ページの一部（縦方向の範囲）を切り出す。上端・下端はブロックの間にするので、ブロックを途中で切らない。

    返すのは (画像, 残したブロックの bbox, 残したブロックの番号, params)
    """
    height, width = image.shape[:2]
    cuts = gaps(boxes, height)
    pairs = [(top, bottom) for top in cuts for bottom in cuts if bottom - top >= height * min_share]
    top, bottom = rng.choice(pairs) if pairs else (0.0, float(height))
    inside = np.where((boxes[:, 1] >= top) & (boxes[:, 3] <= bottom))[0]
    if len(inside) == 0:  # 何も残らない切り方はしない
        top, bottom, inside = 0.0, float(height), np.arange(len(boxes))
    # 横は、残すブロックにかからない範囲で左右の余白を削る
    left = rng.uniform(0, max(float(boxes[inside, 0].min()), 0))
    right = rng.uniform(min(float(boxes[inside, 2].max()), width), width)
    t, b, l, r = int(top), int(np.ceil(bottom)), int(left), int(np.ceil(right))
    shifted = boxes[inside] - np.array([l, t, l, t], dtype=float)
    return image[t:b, l:r].copy(), clip_boxes(shifted, r - l, b - t), inside, {"crop": [l, t, r, b]}


def dark_mode(image: np.ndarray, background: tuple[int, int, int], foreground: tuple[int, int, int]) -> np.ndarray:
    """白地に黒い文字を、暗い背景に明るい文字にする（明るさを反転して、背景色と文字色の間に割り当てる）"""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    ink = (1 - gray)[..., None]  # 文字のところが1
    bg, fg = np.array(background, np.float32), np.array(foreground, np.float32)
    return (bg + ink * (fg - bg)).clip(0, 255).astype(np.uint8)


def tint(image: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    """白いところを color にする（紙の色・ビューアの背景色）。黒い文字は黒いまま"""
    return (image.astype(np.float32) * (np.array(color, np.float32) / 255)).clip(0, 255).astype(np.uint8)


def viewer_frame(
    image: np.ndarray,
    boxes: np.ndarray,
    background: tuple[int, int, int],
    margins: tuple[int, int, int, int],
    border: tuple[int, int, int] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """ページの周りに、ビューアの背景を付ける。margins は (左, 上, 右, 下) の px。
    border を指定すると、ページの縁に1pxの線を引く（ビューアのページの枠・影）"""
    left, top, right, bottom = margins
    height, width = image.shape[:2]
    page = image
    if border is not None:
        page = image.copy()
        page[[0, -1], :] = border
        page[:, [0, -1]] = border
    framed = np.empty((height + top + bottom, width + left + right, 3), np.uint8)
    framed[:] = background
    framed[top : top + height, left : left + width] = page
    return framed, boxes + np.array([left, top, left, top], dtype=float)


def scale(image: np.ndarray, boxes: np.ndarray, factor: float) -> tuple[np.ndarray, np.ndarray]:
    height, width = image.shape[:2]
    size = (max(1, round(width * factor)), max(1, round(height * factor)))
    resized = cv2.resize(image, size, interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_CUBIC)
    return resized, boxes * np.array([size[0] / width, size[1] / height] * 2)


def warp(
    image: np.ndarray, boxes: np.ndarray, corners: np.ndarray, margin: int, border: tuple[int, int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """画像の四隅（左上・右上・右下・左下）を corners に動かす。動かしたページ全体が入る大きさにして、
    周りに margin px の余白を付ける。ページの外は border の色で埋める"""
    height, width = image.shape[:2]
    src = np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float32)
    lowest, highest = corners.min(0), corners.max(0)
    dst = (corners - lowest + margin).astype(np.float32)
    matrix = cv2.getPerspectiveTransform(src, dst)
    size = tuple(int(np.ceil(v)) + 2 * margin for v in highest - lowest)
    warped = cv2.warpPerspective(image, matrix, size, flags=cv2.INTER_LINEAR, borderValue=border)
    # bbox の四隅を同じ変換で動かし、囲む四角にする
    x0, y0, x1, y1 = boxes.T
    points = np.stack([np.stack([x0, y0], -1), np.stack([x1, y0], -1), np.stack([x1, y1], -1), np.stack([x0, y1], -1)], 1)
    moved = cv2.perspectiveTransform(points.reshape(-1, 1, 2).astype(np.float32), matrix).reshape(-1, 4, 2)
    new_boxes = np.concatenate([moved.min(1), moved.max(1)], 1).astype(float)
    return warped, clip_boxes(new_boxes, *size)


# 台形のゆがみで縮める辺（左上・右上・右下・左下の四隅のうち、どの2つか）
KEYSTONE_EDGES = {"top": (0, 1), "right": (1, 2), "bottom": (2, 3), "left": (3, 0)}


def random_corners(
    width: int, height: int, rng: random.Random, max_angle: float, max_skew: float, max_keystone: float = 0.0
) -> tuple[np.ndarray, dict]:
    """斜めから撮ったような四隅の位置。まず1つの辺を縮めて台形にし（カメラが紙に対して傾いている）、
    回して、四隅を少しずつずらす"""
    corners = np.array([[0, 0], [width, 0], [width, height], [0, height]], float)
    params: dict = {}
    keystone = rng.uniform(0, max_keystone)
    if keystone > 0:
        edge = rng.choice(list(KEYSTONE_EDGES))
        a, b = KEYSTONE_EDGES[edge]
        middle = (corners[a] + corners[b]) / 2
        corners[[a, b]] = middle + (corners[[a, b]] - middle) * (1 - keystone)  # 遠い辺は短く写る
        params["keystone"] = {"edge": edge, "amount": round(keystone, 3)}
    angle = np.deg2rad(rng.uniform(-max_angle, max_angle))
    center = np.array([width / 2, height / 2])
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    corners = (corners - center) @ rotation.T + center
    corners += np.array([[rng.uniform(-1, 1) * width, rng.uniform(-1, 1) * height] for _ in range(4)]) * max_skew
    return corners, {"angle": round(float(np.rad2deg(angle)), 2), "skew": max_skew, **params}


def bend(image: np.ndarray, boxes: np.ndarray, amount: float, fill: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    """紙のたわみ。横の位置 x の列を、縦に amount * sin(π x / 幅) px ずらす（行が弓なりに曲がる）。
    はみ出さないように上下に |amount| px 広げ、空いたところは fill の色で埋める"""
    height, width = image.shape[:2]
    pad = int(np.ceil(abs(amount)))
    xs = np.arange(width, dtype=np.float32)
    shift = (amount * np.sin(np.pi * (xs + 0.5) / width)).astype(np.float32)
    map_x = np.broadcast_to(xs, (height + 2 * pad, width)).copy()
    map_y = (np.arange(height + 2 * pad, dtype=np.float32)[:, None] - pad - shift[None, :]).astype(np.float32)
    bent = cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
    # bbox は、上下の辺の何点かを同じだけずらして、それを囲む
    samples = np.linspace(boxes[:, 0], boxes[:, 2], 16, axis=1) if len(boxes) else np.zeros((0, 16))
    moved = amount * np.sin(np.pi * (samples + 0.5) / width)
    new_boxes = boxes.copy()
    if len(boxes):
        new_boxes[:, 1] = boxes[:, 1] + pad + moved.min(1)
        new_boxes[:, 3] = boxes[:, 3] + pad + moved.max(1)
    return bent, clip_boxes(new_boxes, width, height + 2 * pad)


def lighting(image: np.ndarray, rng: random.Random, strength: float) -> np.ndarray:
    """明るさのむら（片側が暗い）。strength は一番暗いところの暗さ（0〜1）"""
    height, width = image.shape[:2]
    theta = rng.uniform(0, 2 * np.pi)
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    ramp = (xs / width - 0.5) * np.cos(theta) + (ys / height - 0.5) * np.sin(theta)  # -0.7〜0.7 くらい
    gain = 1 - strength * (ramp - ramp.min()) / max(float(ramp.max() - ramp.min()), 1e-6)
    return (image.astype(np.float32) * gain[..., None]).clip(0, 255).astype(np.uint8)


def shadow(image: np.ndarray, rng: random.Random, strength: float, share: float) -> np.ndarray:
    """手やスマホの影。画像の端から share（0〜1）の広さにかかる、縁のぼけた暗い部分。strength は暗さ（0〜1）"""
    height, width = image.shape[:2]
    theta = rng.uniform(0, 2 * np.pi)
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    ramp = (xs / width - 0.5) * np.cos(theta) + (ys / height - 0.5) * np.sin(theta)
    mask = (ramp > np.quantile(ramp, 1 - share)).astype(np.float32)
    mask = cv2.GaussianBlur(mask, (0, 0), max(height, width) * rng.uniform(0.01, 0.05))  # 影の縁のぼけ
    return (image.astype(np.float32) * (1 - strength * mask)[..., None]).clip(0, 255).astype(np.uint8)


def glare(image: np.ndarray, rng: random.Random, strength: float) -> np.ndarray:
    """光の反射。楕円の形に白っぽくなる（真ん中が一番強い）。strength は真ん中で白に近づける割合（0〜1）"""
    height, width = image.shape[:2]
    cx, cy = rng.uniform(0.1, 0.9) * width, rng.uniform(0.1, 0.9) * height
    rx, ry = rng.uniform(0.08, 0.3) * width, rng.uniform(0.05, 0.2) * height
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    mask = np.exp(-(((xs - cx) / rx) ** 2 + ((ys - cy) / ry) ** 2))
    out = image.astype(np.float32)
    return (out + (255 - out) * (strength * mask)[..., None]).clip(0, 255).astype(np.uint8)


def color_cast(image: np.ndarray, gains: tuple[float, float, float]) -> np.ndarray:
    """色かぶり（電球の黄色っぽさ・蛍光灯の青っぽさ）。R・G・B にそれぞれ gains を掛ける"""
    return (image.astype(np.float32) * np.array(gains, np.float32)).clip(0, 255).astype(np.uint8)


def resize_long_side(image: np.ndarray, boxes: np.ndarray, long_side: int) -> tuple[np.ndarray, np.ndarray, float]:
    """長い辺が long_side px になるように拡大・縮小する。返すのは (画像, bbox, 倍率)"""
    factor = long_side / max(image.shape[:2])
    resized, moved = scale(image, boxes, factor)
    return resized, moved, factor


def motion_blur(image: np.ndarray, length: int, angle: float) -> np.ndarray:
    """手ぶれ。angle（度）の向きに length px 流れる"""
    if length <= 1:
        return image
    kernel = np.zeros((length, length), np.float32)
    kernel[length // 2, :] = 1
    rotation = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle, 1.0)
    kernel = cv2.warpAffine(kernel, rotation, (length, length))
    return cv2.filter2D(image, -1, kernel / max(float(kernel.sum()), 1e-6))


def sharpen(image: np.ndarray, amount: float) -> np.ndarray:
    """スマホのカメラがかけるシャープ処理（アンシャープマスク）。文字の縁が強くなり、ノイズも目立つ"""
    soft = cv2.GaussianBlur(image, (0, 0), 1.0).astype(np.float32)
    return (image.astype(np.float32) * (1 + amount) - soft * amount).clip(0, 255).astype(np.uint8)


def blur(image: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(image, (0, 0), sigma) if sigma > 0 else image


def noise(image: np.ndarray, rng: random.Random, sigma: float) -> np.ndarray:
    gen = np.random.default_rng(rng.getrandbits(32))
    return (image.astype(np.float32) + gen.normal(0, sigma, image.shape)).clip(0, 255).astype(np.uint8)


# ---- style ごとの組み合わせ ----


def augment(image: np.ndarray, boxes: list[Bbox], style: str, rng: random.Random) -> Augmented:
    """style（STYLES のどれか）に従って画像を崩す"""
    if style not in STYLES:
        raise ValueError(f"不明なstyleです: {style!r}（使えるのは {STYLES}）")
    arr = np.array(boxes, dtype=float).reshape(-1, 4)
    keep = np.arange(len(boxes))
    params: dict = {"style": style}
    quality = None

    if style == "screenshot":
        full_height = image.shape[0]
        cut_top = cut_bottom = False  # 画面の上端・下端でページが切れているか
        if rng.random() < 0.5 and len(boxes) > 0:
            image, arr, keep, crop_params = crop(image, arr, rng, min_share=0.3)
            params.update(crop_params)
            _, t, _, b = crop_params["crop"]
            cut_top, cut_bottom = t > 0, b < full_height
        r = rng.random()
        if r < 0.3:
            background, foreground = rng.choice(DARK_BACKGROUNDS), rng.choice(DARK_FOREGROUNDS)
            image = dark_mode(image, background, foreground)
            params["dark_mode"] = {"background": background, "foreground": foreground}
        elif r < 0.6:
            color = rng.choice(LIGHT_BACKGROUNDS)
            image = tint(image, color)
            params["background"] = color
        if rng.random() < 0.6:  # ビューアの画面ごと撮った（ページの周りに背景が写る）
            height, width = image.shape[:2]
            side = int(width * rng.uniform(0.02, 0.25))  # 画面の横幅がページより広い分（左右ほぼ同じ）
            left, right = side, max(0, side + rng.randint(-3, 3))
            # 上下は、ページが画面の端で切れていなければ、ページの間の背景が見える
            top = 0 if cut_top else int(height * rng.uniform(0.01, 0.06))
            bottom = 0 if cut_bottom else int(height * rng.uniform(0.01, 0.06))
            margins = (left, top, right, bottom)
            background = rng.choice(VIEWER_BACKGROUNDS)
            border = tuple(max(c - 40, 0) for c in background) if rng.random() < 0.5 else None
            image, arr = viewer_frame(image, arr, background, margins, border)
            params["viewer"] = {"background": background, "margins": list(margins), "border": border}
        factor = rng.uniform(0.5, 1.0)
        image, arr = scale(image, arr, factor)
        params["scale"] = round(factor, 3)
        if rng.random() < 0.5:
            quality = rng.randint(50, 95)

    elif style == "photo":
        paper = (255, 255, 255)
        if rng.random() < 0.7:
            paper = rng.choice(LIGHT_BACKGROUNDS)
            image = tint(image, paper)
            params["paper"] = paper
        if rng.random() < 0.5:  # 紙のたわみ（ページの高さの1.5%まで。上にも下にも曲がる）
            amount = rng.uniform(-0.015, 0.015) * image.shape[0]
            image, arr = bend(image, arr, amount, paper)
            params["bend"] = round(amount, 1)
        # 傾き・台形のゆがみ。紙いっぱいに撮った想定で、ページの外は紙の色で埋める（机は写さない）
        height, width = image.shape[:2]
        corners, corner_params = random_corners(width, height, rng, max_angle=8.0, max_skew=0.02, max_keystone=0.15)
        margin = int(max(width, height) * rng.uniform(0.0, 0.03))
        image, arr = warp(image, arr, corners, margin, paper)
        params.update(corner_params, margin=margin)
        strength = rng.uniform(0.0, 0.4)
        image = lighting(image, rng, strength)
        params["lighting"] = round(strength, 3)
        if rng.random() < 0.4:
            dark, share = rng.uniform(0.15, 0.5), rng.uniform(0.1, 0.5)
            image = shadow(image, rng, dark, share)
            params["shadow"] = {"strength": round(dark, 3), "share": round(share, 3)}
        if rng.random() < 0.25:
            shine = rng.uniform(0.3, 0.7)
            image = glare(image, rng, shine)
            params["glare"] = round(shine, 3)
        if rng.random() < 0.5:
            gains = tuple(round(rng.uniform(0.94, 1.06), 3) for _ in range(3))
            image = color_cast(image, gains)
            params["color_cast"] = list(gains)
        # 送ったり保存したりするときの大きさ（長い辺）。ぼけ・ノイズは、この大きさの画素で付ける
        image, arr, factor = resize_long_side(image, arr, rng.randint(1000, 2000))
        params["scale"] = round(factor, 3)
        sigma_blur = rng.uniform(0.0, 1.5)  # ピンぼけ
        image = blur(image, sigma_blur)
        params["blur"] = round(sigma_blur, 2)
        if rng.random() < 0.3:
            length, direction = rng.randint(3, 9), rng.uniform(0, 180)
            image = motion_blur(image, length, direction)
            params["motion_blur"] = {"length": length, "angle": round(direction, 1)}
        sigma_noise = rng.uniform(1.0, 8.0)
        image = noise(image, rng, sigma_noise)
        params["noise"] = round(sigma_noise, 2)
        if rng.random() < 0.5:
            amount = rng.uniform(0.3, 1.0)
            image = sharpen(image, amount)
            params["sharpen"] = round(amount, 2)
        quality = rng.randint(60, 92)

    if quality is not None:  # JPEGの劣化は、保存するときにこの品質で保存して付ける（2回圧縮しないように）
        params["jpeg_quality"] = quality
    out_boxes = [tuple(round(float(v), 1) for v in box) for box in arr]
    return Augmented(image, out_boxes, [int(i) for i in keep], params, quality)
