from PIL import Image
import numpy as np
import argparse
from collections import deque


def _largest_connected_component(binary: np.ndarray) -> np.ndarray:
    """Keep only the largest 4-connected foreground component."""
    h, w = binary.shape
    visited = np.zeros((h, w), dtype=bool)
    best_coords = []

    for y in range(h):
        for x in range(w):
            if not binary[y, x] or visited[y, x]:
                continue
            q = deque([(y, x)])
            visited[y, x] = True
            coords = []
            while q:
                cy, cx = q.popleft()
                coords.append((cy, cx))
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < h and 0 <= nx < w and binary[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        q.append((ny, nx))
            if len(coords) > len(best_coords):
                best_coords = coords

    out = np.zeros((h, w), dtype=bool)
    for y, x in best_coords:
        out[y, x] = True
    return out


def _whitebg_mask_from_rgb(rgb: np.ndarray, white_thresh: int = 245, keep_largest: bool = True) -> np.ndarray:
    """
    Extract foreground from white-background product images.
    Strategy:
      1) Mark very bright pixels as possible white background.
      2) Flood-fill from borders to get true background.
      3) Foreground = not background.
      4) Optionally keep largest connected component.
    """
    h, w, _ = rgb.shape
    bright = (
        (rgb[:, :, 0] >= white_thresh)
        & (rgb[:, :, 1] >= white_thresh)
        & (rgb[:, :, 2] >= white_thresh)
    )

    # Flood fill bright area connected to image borders as background
    background = np.zeros((h, w), dtype=bool)
    q = deque()

    for x in range(w):
        if bright[0, x]:
            background[0, x] = True
            q.append((0, x))
        if bright[h - 1, x] and not background[h - 1, x]:
            background[h - 1, x] = True
            q.append((h - 1, x))
    for y in range(h):
        if bright[y, 0] and not background[y, 0]:
            background[y, 0] = True
            q.append((y, 0))
        if bright[y, w - 1] and not background[y, w - 1]:
            background[y, w - 1] = True
            q.append((y, w - 1))

    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and bright[ny, nx] and not background[ny, nx]:
                background[ny, nx] = True
                q.append((ny, nx))

    foreground = ~background
    if keep_largest:
        foreground = _largest_connected_component(foreground)
    return np.where(foreground, 255, 0).astype(np.uint8)


def _build_mask_array(
    image_path: str,
    mode: str = "auto",
    white_thresh: int = 245,
    keep_largest: bool = True,
    min_fg_ratio: float = 0.005,
) -> tuple[np.ndarray, tuple[int, int], np.ndarray]:
    """
    mode:
      - auto: 智能三段式（alpha -> whitebg -> full）
      - full: 强制全白 mask（整图可编辑）
      - alpha: 强制用 alpha（若无 alpha 则报错）
      - whitebg: 白底商品图自动抠前景（阈值 + 连通域）
    """
    img = Image.open(image_path).convert("RGBA")
    w, h = img.size

    rgba = np.array(img, dtype=np.uint8)  # [H, W, 4]
    rgb = rgba[:, :, :3]                  # [H, W, 3]
    alpha = rgba[:, :, 3]                 # [H, W]

    if mode == "full":
        mask = np.full((h, w), 255, dtype=np.uint8)
    elif mode == "alpha":
        if np.all(alpha == 255):
            raise ValueError("图片没有可用 alpha mask（alpha 全不透明）。")
        mask = alpha
    elif mode == "whitebg":
        mask = _whitebg_mask_from_rgb(rgb, white_thresh=white_thresh, keep_largest=keep_largest)
    else:  # auto
        # 智能三段式：
        # 1) 优先使用有效 alpha
        # 2) 否则尝试 whitebg 前景分割
        # 3) 若前景过少（几乎全空）则兜底 full
        if not np.all(alpha == 255):
            mask = alpha
        else:
            candidate = _whitebg_mask_from_rgb(rgb, white_thresh=white_thresh, keep_largest=keep_largest)
            fg_ratio = float(np.count_nonzero(candidate)) / float(candidate.size)
            if fg_ratio >= min_fg_ratio:
                mask = candidate
            else:
                mask = np.full((h, w), 255, dtype=np.uint8)
    return mask, (w, h), rgba


def make_mask_from_image(
    image_path: str,
    mask_path: str,
    mode: str = "auto",
    white_thresh: int = 245,
    keep_largest: bool = True,
    min_fg_ratio: float = 0.005,
):
    mask, (w, h), _ = _build_mask_array(
        image_path,
        mode,
        white_thresh=white_thresh,
        keep_largest=keep_largest,
        min_fg_ratio=min_fg_ratio,
    )

    # 存成单通道灰度图（ComfyUI 常见可用格式）
    Image.fromarray(mask, mode="L").save(mask_path)
    print(f"image size: {w}x{h}")
    print(f"mask size : {mask.shape[1]}x{mask.shape[0]}")
    print(f"saved mask: {mask_path}")


def make_rgba_with_mask(
    image_path: str,
    out_path: str,
    mode: str = "auto",
    white_thresh: int = 245,
    keep_largest: bool = True,
    min_fg_ratio: float = 0.005,
):
    """
    输出 RGBA 图，alpha 通道直接写入 mask。
    这样在 ComfyUI 里用普通 Load Image，MASK 输出通常可直接读取 alpha。
    """
    mask, (w, h), rgba = _build_mask_array(
        image_path,
        mode,
        white_thresh=white_thresh,
        keep_largest=keep_largest,
        min_fg_ratio=min_fg_ratio,
    )
    rgba[:, :, 3] = mask
    Image.fromarray(rgba, mode="RGBA").save(out_path)
    print(f"image size: {w}x{h}")
    print(f"mask size : {mask.shape[1]}x{mask.shape[0]}")
    print(f"saved rgba-with-alpha-mask: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="输入图片路径")
    parser.add_argument("--out", default="mask.png", help="输出 mask 路径")
    parser.add_argument("--mode", default="auto", choices=["auto", "full", "alpha", "whitebg"])
    parser.add_argument("--white-thresh", type=int, default=245, help="whitebg 模式下白底阈值(0-255)")
    parser.add_argument(
        "--min-fg-ratio",
        type=float,
        default=0.005,
        help="auto 模式下最小前景占比阈值（低于该值回退为 full）",
    )
    parser.add_argument(
        "--no-keep-largest",
        action="store_true",
        help="whitebg 模式不只保留最大连通域",
    )
    parser.add_argument(
        "--format",
        default="mask",
        choices=["mask", "rgba"],
        help="mask: 输出灰度 mask；rgba: 输出 RGBA 且 alpha=mask",
    )
    args = parser.parse_args()

    keep_largest = not args.no_keep_largest
    if args.format == "rgba":
        make_rgba_with_mask(
            args.image,
            args.out,
            args.mode,
            white_thresh=args.white_thresh,
            keep_largest=keep_largest,
            min_fg_ratio=args.min_fg_ratio,
        )
    else:
        make_mask_from_image(
            args.image,
            args.out,
            args.mode,
            white_thresh=args.white_thresh,
            keep_largest=keep_largest,
            min_fg_ratio=args.min_fg_ratio,
        )