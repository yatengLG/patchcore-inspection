# -*- coding: utf-8 -*-
# @Author  : LG

import argparse
import io
import math
import os
import random
import shutil
import statistics
import threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageChops, ImageEnhance, ImageFilter

try:
    from tqdm import tqdm
except ImportError:  # tqdm 为可选依赖，未安装时退化为无进度条
    def tqdm(iterable=None, **kwargs):
        return iterable

# 视为图片的后缀，其余文件（license.txt / readme.txt 等）原样拷贝
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
# 边缘背景色估计失败时的兜底填充色
FILL_COLOR = (114, 114, 114)
# ground_truth 中 mask 文件名形如 000_mask.png
MASK_SUFFIX = "_mask"

# ---------------------------------------------------------------------------
# 增广参数（P1 初始范围，可按需要调整）
# ---------------------------------------------------------------------------
# 每张原图额外生成的假数据数量，原图本身也会保留
NUM_VARIANTS = 4
# 默认并行度（进程池不可用时自动回退到线程池）
DEFAULT_WORKERS = min(8, os.cpu_count() or 1)
# 旋转角度范围：[-MAX_ROTATION, MAX_ROTATION]
MAX_ROTATION = 30.0
# 透视抖动比例，相对于图像宽/高
MAX_PERSPECTIVE = 0.08
# 各增广的触发概率
PERSPECTIVE_PROB = 0.7
DOWNSAMPLE_PROB = 0.5
BLUR_PROB = 0.5
PHOTOMETRIC_PROB = 0.7
NOISE_PROB = 0.3
JPEG_PROB = 0.3
# 模糊/噪声等强度范围
GAUSSIAN_BLUR_RANGE = (0.2, 1.5)
MOTION_BLUR_RANGE = (3, 7)
MAX_DOWNSAMPLE = 2.0
NOISE_SIGMA_RANGE = (2.0, 8.0)
JPEG_QUALITY_RANGE = (50, 95)
BRIGHTNESS_RANGE = (0.8, 1.2)
CONTRAST_RANGE = (0.8, 1.2)
GAMMA_RANGE = (0.8, 1.2)
# 填充背景中加入的轻微噪声，避免纯色平面过于“假”
BACKGROUND_NOISE_SIGMA = 2.0


@dataclass(frozen=True)
class AugmentConfig:
    """所有增广参数；CLI 与 generate_mvtec_fake 共用。"""

    rotation: float = MAX_ROTATION
    perspective: float = MAX_PERSPECTIVE
    perspective_prob: float = PERSPECTIVE_PROB
    downsample: tuple = (1.0, MAX_DOWNSAMPLE)
    downsample_prob: float = DOWNSAMPLE_PROB
    blur_prob: float = BLUR_PROB
    gaussian_blur: tuple = GAUSSIAN_BLUR_RANGE
    motion_blur: tuple = MOTION_BLUR_RANGE
    photometric_prob: float = PHOTOMETRIC_PROB
    brightness: tuple = BRIGHTNESS_RANGE
    contrast: tuple = CONTRAST_RANGE
    gamma: tuple = GAMMA_RANGE
    noise_prob: float = NOISE_PROB
    noise_sigma: tuple = NOISE_SIGMA_RANGE
    jpeg_prob: float = JPEG_PROB
    jpeg_quality: tuple = JPEG_QUALITY_RANGE
    background_noise: float = BACKGROUND_NOISE_SIGMA

    def __post_init__(self):
        if not 0 <= self.rotation <= 180:
            raise ValueError(f"rotation 需在 [0, 180]，当前为 {self.rotation}")
        if not 0 <= self.perspective <= 1:
            raise ValueError(f"perspective 需在 [0, 1]，当前为 {self.perspective}")
        for name in (
            "perspective_prob", "downsample_prob", "blur_prob",
            "photometric_prob", "noise_prob", "jpeg_prob",
        ):
            value = getattr(self, name)
            if not 0 <= value <= 1:
                raise ValueError(f"{name} 需在 [0, 1]，当前为 {value}")
        for name in ("downsample", "gaussian_blur", "motion_blur", "brightness",
                     "contrast", "gamma", "noise_sigma", "jpeg_quality"):
            low, high = getattr(self, name)
            if low > high:
                raise ValueError(f"{name} 的下界不能大于上界: {low} > {high}")
        if self.downsample[0] < 1.0:
            raise ValueError(f"downsample 下界需 >= 1.0，当前为 {self.downsample[0]}")
        if self.gaussian_blur[0] < 0 or self.motion_blur[0] < 1:
            raise ValueError("gaussian_blur/motion_blur 必须为正")
        for name in ("brightness", "contrast", "gamma"):
            if getattr(self, name)[0] <= 0:
                raise ValueError(f"{name} 必须为正")
        if not 1 <= self.jpeg_quality[0] <= self.jpeg_quality[1] <= 100:
            raise ValueError(f"jpeg_quality 需在 [1, 100]，当前为 {self.jpeg_quality}")
        if self.background_noise < 0:
            raise ValueError(f"background_noise 不能为负: {self.background_noise}")

# 每个线程/进程使用独立的随机数生成器，保证多进程时结果可复现
_thread_local = threading.local()


def _rng():
    if not hasattr(_thread_local, "rng"):
        _thread_local.rng = random.Random()
    return _thread_local.rng


def _is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES


def _list_images(directory: Path):
    """返回目录下所有图片，按文件名排序，保证结果可复现。"""
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.iterdir() if _is_image(p))


def _mask_index(mask_dir: Path) -> dict:
    """建立 mask 文件名主干到路径的映射，如 000_mask.png -> {000: path}。"""
    index = {}
    for mask_path in _list_images(mask_dir):
        stem = mask_path.stem
        if stem.endswith(MASK_SUFFIX):
            stem = stem[: -len(MASK_SUFFIX)]
        index[stem] = mask_path
    return index


def _copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        # 覆盖上一次生成结果；Windows 下只读文件需先解除只读
        try:
            dst.chmod(0o666)
        except OSError:
            pass
        dst.unlink()
    shutil.copyfile(src, dst)


def _variant_rel(rel_path: Path, index: int) -> Path:
    """001.png -> 00101.png；001_mask.png -> 001_mask01.png。"""
    return rel_path.with_name(f"{rel_path.stem}{index:02d}{rel_path.suffix}")


def _edge_background(image: Image.Image) -> tuple:
    """
    用图像四周边缘像素的中位数估计背景色，替代固定的 114 灰。

    比直接 reflect/replicate 更安全：缩放后的填充区域不会复制出额外的目标。
    """
    width, height = image.size
    step = max(1, min(width, height) // 64)
    pixels = []
    for x in range(0, width, step):
        pixels.append(image.getpixel((x, 0)))
        pixels.append(image.getpixel((x, height - 1)))
    for y in range(0, height, step):
        pixels.append(image.getpixel((0, y)))
        pixels.append(image.getpixel((width - 1, y)))
    if not pixels:
        return FILL_COLOR
    return tuple(int(statistics.median(p[channel] for p in pixels)) for channel in range(3))


def _background_canvas(size, color, noise_sigma=BACKGROUND_NOISE_SIGMA) -> Image.Image:
    """生成带轻微噪声的背景画布，避免大块纯色平面。"""
    canvas = Image.new("RGB", size, color)
    if noise_sigma > 0:
        noise = Image.effect_noise(size, noise_sigma).convert("RGB")
        canvas = ImageChops.add(canvas, noise, scale=1.0, offset=-128)
    return canvas


def _solve_linear(matrix, rhs):
    """高斯消元求解小型线性方程组，返回 None 表示奇异。"""
    n = len(rhs)
    a = [list(row) + [rhs[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[pivot][col]) < 1e-12:
            return None
        if pivot != col:
            a[col], a[pivot] = a[pivot], a[col]
        for row in range(col + 1, n):
            factor = a[row][col] / a[col][col]
            if factor == 0:
                continue
            for k in range(col, n + 1):
                a[row][k] -= factor * a[col][k]
    result = [0.0] * n
    for row in range(n - 1, -1, -1):
        acc = a[row][n] - sum(a[row][k] * result[k] for k in range(row + 1, n))
        result[row] = acc / a[row][row]
    return result


def _perspective_coeffs(size, amount):
    """
    生成透视变换系数：输出画布的四个角映射到输入图像中被随机抖动的四个角。

    与 PIL Image.transform(Image.PERSPECTIVE, ...) 的系数顺序一致。
    """
    width, height = size
    dst = [(0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)]
    src = [
        (0 + _rng().uniform(-amount, amount) * width,
         0 + _rng().uniform(-amount, amount) * height),
        (width - 1 + _rng().uniform(-amount, amount) * width,
         0 + _rng().uniform(-amount, amount) * height),
        (width - 1 + _rng().uniform(-amount, amount) * width,
         height - 1 + _rng().uniform(-amount, amount) * height),
        (0 + _rng().uniform(-amount, amount) * width,
         height - 1 + _rng().uniform(-amount, amount) * height),
    ]
    matrix = []
    rhs = []
    for (x, y), (u, v) in zip(dst, src):
        matrix.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        rhs.append(u)
        matrix.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        rhs.append(v)
    coeffs = _solve_linear(matrix, rhs)
    return tuple(coeffs) if coeffs is not None else None


def _motion_blur(image: Image.Image, length: int, background) -> Image.Image:
    """沿随机方向做运动模糊：叠加若干沿该方向的平移副本。"""
    width, height = image.size
    angle = _rng().uniform(0, math.pi)
    dx, dy = math.cos(angle), math.sin(angle)
    half = max(1, int(round(length / 2)))
    offsets = [
        (int(round(dx * t)), int(round(dy * t)))
        for t in range(-half, half + 1)
    ]
    accumulated = None
    for i, offset in enumerate(offsets):
        shifted = Image.new("RGB", (width, height), background)
        shifted.paste(image, offset)
        if accumulated is None:
            accumulated = shifted
        else:
            accumulated = Image.blend(accumulated, shifted, 1.0 / (i + 1))
    return accumulated


def _sample_params(scales, config):
    """采样一组增广参数，几何参数会被 image / mask 共用。"""
    params = {
        "scale": _rng().uniform(scales[0], scales[1]),
        "angle": _rng().uniform(-config.rotation, config.rotation),
        "perspective": _rng().uniform(0.0, config.perspective)
        if _rng().random() < config.perspective_prob else 0.0,
        "downsample": _rng().uniform(*config.downsample)
        if _rng().random() < config.downsample_prob else 1.0,
        "blur": None,
        "brightness": _rng().uniform(*config.brightness)
        if _rng().random() < config.photometric_prob else 1.0,
        "contrast": _rng().uniform(*config.contrast)
        if _rng().random() < config.photometric_prob else 1.0,
        "gamma": _rng().uniform(*config.gamma)
        if _rng().random() < config.photometric_prob else 1.0,
        "noise": _rng().uniform(*config.noise_sigma)
        if _rng().random() < config.noise_prob else 0.0,
        "jpeg": _rng().randint(*config.jpeg_quality)
        if _rng().random() < config.jpeg_prob else None,
    }
    if _rng().random() < config.blur_prob:
        if _rng().random() < 0.5:
            params["blur"] = ("gaussian", _rng().uniform(*config.gaussian_blur))
        else:
            params["blur"] = ("motion", _rng().randint(*config.motion_blur))
    return params


def _apply_photometric(image, params):
    if params["brightness"] != 1.0:
        image = ImageEnhance.Brightness(image).enhance(params["brightness"])
    if params["contrast"] != 1.0:
        image = ImageEnhance.Contrast(image).enhance(params["contrast"])
    gamma = params["gamma"]
    if gamma != 1.0:
        lut = [
            max(0, min(255, int(round(255.0 * ((i / 255.0) ** gamma)))))
            for i in range(256)
        ]
        image = image.point(lut * 3)
    return image


def _apply_noise(image, sigma):
    noise = Image.effect_noise(image.size, sigma).convert("RGB")
    return ImageChops.add(image, noise, scale=1.0, offset=-128)


def _apply_jpeg(image, quality):
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        return decoded.convert("RGB")


def _augment(image, mask, params, background, base_canvas, centered=False):
    """
    对一张图及其 mask 施加同一组几何变换，再对图像做模糊/光度/噪声/JPEG 增广。

    Args:
        image:       RGB 原图
        mask:        L 模式 mask，或 None
        params:      增广参数
        background:  由原图边缘估计出的背景色
        base_canvas: 预生成的带噪声背景画布，避免每个变体重复生成
        centered:    兜底模式，目标放在画布中央，保证 mask 不被裁掉

    Returns:
        (augmented_image, augmented_mask_or_None)
    """
    width, height = image.size

    # 1) 旋转
    angle = params["angle"]
    if abs(angle) > 0.01:
        image = image.rotate(
            angle, resample=Image.BICUBIC, expand=False, fillcolor=background
        )
        if mask is not None:
            mask = mask.rotate(
                angle, resample=Image.NEAREST, expand=False, fillcolor=0
            )

    # 2) 透视
    perspective = params["perspective"]
    if perspective > 0:
        coeffs = _perspective_coeffs((width, height), perspective)
        if coeffs is not None:
            image = image.transform(
                (width, height), Image.PERSPECTIVE, coeffs,
                resample=Image.BICUBIC, fillcolor=background,
            )
            if mask is not None:
                mask = mask.transform(
                    (width, height), Image.PERSPECTIVE, coeffs,
                    resample=Image.NEAREST, fillcolor=0,
                )

    # 3) 缩放
    new_width = max(1, min(width, int(round(width * params["scale"]))))
    new_height = max(1, min(height, int(round(height * params["scale"]))))
    image = image.resize((new_width, new_height), Image.LANCZOS)
    if mask is not None:
        mask = mask.resize((new_width, new_height), Image.NEAREST)

    # 4) 随机位置粘贴到背景画布
    if centered:
        left = (width - new_width) // 2
        top = (height - new_height) // 2
    else:
        left = _rng().randint(0, width - new_width)
        top = _rng().randint(0, height - new_height)
    canvas = base_canvas.copy()
    canvas.paste(image, (left, top))

    if mask is not None:
        mask_canvas = Image.new("L", (width, height), 0)
        mask_canvas.paste(mask, (left, top))
    else:
        mask_canvas = None

    # 5) 模拟低分辨率采集：先下采样再上采样
    factor = params["downsample"]
    if factor > 1.01:
        small = canvas.resize(
            (max(1, int(round(width / factor))), max(1, int(round(height / factor)))),
            Image.BICUBIC,
        )
        canvas = small.resize((width, height), Image.BICUBIC)

    # 6) 模糊
    if params["blur"] is not None:
        kind, strength = params["blur"]
        if kind == "gaussian":
            canvas = canvas.filter(ImageFilter.GaussianBlur(radius=strength))
        else:
            canvas = _motion_blur(canvas, strength, background)

    # 7) 光度
    canvas = _apply_photometric(canvas, params)

    # 8) 噪声
    if params["noise"] > 0:
        canvas = _apply_noise(canvas, params["noise"])

    # 9) JPEG 压缩
    if params["jpeg"] is not None:
        canvas = _apply_jpeg(canvas, params["jpeg"])

    return canvas, mask_canvas


def _create_variant(image, mask, scales, background, base_canvas, config):
    """
    生成一个变体；若 mask 被旋转/透视/平移裁空则重试，
    最终兜底为无旋转、无透视、目标居中的安全变换。
    """
    for _ in range(4):
        params = _sample_params(scales, config)
        out_image, out_mask = _augment(
            image.copy(), mask.copy() if mask is not None else None,
            params, background, base_canvas,
        )
        if out_mask is None or out_mask.getbbox() is not None:
            return out_image, out_mask

    params = _sample_params(scales, config)
    params["angle"] = 0.0
    params["perspective"] = 0.0
    params["blur"] = None
    params["downsample"] = 1.0
    params["scale"] = max(0.6, params["scale"])
    return _augment(
        image.copy(), mask.copy() if mask is not None else None,
        params, background, base_canvas, centered=True,
    )


def _save_image(image, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in {".jpg", ".jpeg"}:
        image.save(path, quality=95)
    else:
        image.save(path)


def _augment_one_image(task):
    """线程/进程池的工作单元：处理一张原图，复制原图并生成 num_variants 个变体。"""
    (
        image_path, mask_path, image_rel, mask_rel,
        fake_root, scales, num_variants, config, task_seed,
    ) = task
    _thread_local.rng = random.Random(task_seed)

    image_path = Path(image_path)
    fake_root = Path(fake_root)
    image_rel = Path(image_rel)

    _copy_file(image_path, fake_root / image_rel)

    mask_image = None
    if mask_path is not None:
        mask_path = Path(mask_path)
        mask_rel = Path(mask_rel)
        _copy_file(mask_path, fake_root / mask_rel)
        with Image.open(mask_path) as opened:
            mask_image = opened.convert("L")

    with Image.open(image_path) as opened:
        image = opened.convert("RGB")
    background = _edge_background(image)
    base_canvas = _background_canvas(
        image.size, background, config.background_noise
    )

    for index in range(1, num_variants + 1):
        out_image, out_mask = _create_variant(
            image, mask_image, scales, background, base_canvas, config
        )
        _save_image(out_image, fake_root / _variant_rel(image_rel, index))
        if mask_rel is not None:
            _save_image(out_mask, fake_root / _variant_rel(mask_rel, index))
    return image_path.name


def _run_tasks(tasks, workers, desc):
    """优先用进程池并行；Windows 沙箱/受限环境下自动回退到线程池。"""
    if not tasks:
        return
    if workers <= 1:
        for task in tqdm(tasks, desc=desc):
            _augment_one_image(task)
        return

    try:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            list(tqdm(
                executor.map(_augment_one_image, tasks, chunksize=1),
                total=len(tasks), desc=desc,
            ))
        return
    except (PermissionError, OSError) as error:
        print(f"[warn] process pool unavailable ({error}), falling back to thread pool")

    with ThreadPoolExecutor(max_workers=workers) as executor:
        list(tqdm(
            executor.map(_augment_one_image, tasks),
            total=len(tasks), desc=desc,
        ))


def generate_mvtec_fake(
    mvtec_root,
    fake_root,
    scales: tuple[float, float] = (0.4, 0.8),
    seed: int = None,
    num_variants: int = NUM_VARIANTS,
    workers: int = 1,
    augment_config: AugmentConfig = None,
):
    """
    生成变换后的假数据：original + fake 混合。

    每个输入图片会保留原图，并额外生成 num_variants 个增广变体，
    如 001.png -> 00101.png、00102.png、00103.png、00104.png。
    test 中的 mask 与图像使用完全相同的几何变换，mask 变体命名为
    001_mask01.png 等，保证排序后仍与图像一一对应。

    增广包括：缩放（scales）、随机旋转、透视、随机平移、低分辨率退化、
    高斯/运动模糊、亮度/对比度/gamma、噪声、JPEG 压缩。
    填充改用原图边缘背景色估计，不再使用固定 114 灰。

    Args:
        mvtec_root:   mvtec数据集，类别目录，如mvtec/bottle
        fake_root:    fake数据存储目录
        scales:       缩放范围
        seed:         随机种子，便于复现，默认 None
        num_variants: 每张原图生成的增广变体数量，默认 4
        workers:      并行进程/线程数，1 为串行
        augment_config: 增广参数配置，默认使用 AugmentConfig() 中的默认值

    Returns:
        None
    """
    mvtec_root = Path(mvtec_root)
    fake_root = Path(fake_root)
    config = augment_config if augment_config is not None else AugmentConfig()

    if not mvtec_root.is_dir():
        raise FileNotFoundError(f"mvtec类别目录不存在: {mvtec_root}")
    low, high = scales
    if not 0 < low <= high <= 1.0:
        raise ValueError(f"scales 需满足 0 < low <= high <= 1, 当前为 {scales}")
    if num_variants < 0:
        raise ValueError(f"num_variants 不能为负数: {num_variants}")
    if workers < 1:
        raise ValueError(f"workers 必须 >= 1: {workers}")

    base_seed = seed if seed is not None else random.SystemRandom().randrange(1 << 30)

    # 1. 完整复刻原始目录结构（含空目录）及非图片文件
    for src_dir, _, filenames in os.walk(mvtec_root):
        rel_dir = Path(src_dir).relative_to(mvtec_root)
        (fake_root / rel_dir).mkdir(parents=True, exist_ok=True)
        for filename in filenames:
            src_file = Path(src_dir) / filename
            if _is_image(src_file):
                continue
            _copy_file(src_file, fake_root / rel_dir / filename)

    used_masks = set()
    tasks = []
    for split in ("train", "test"):
        split_root = mvtec_root / split
        anomaly_dirs = (
            sorted(p for p in split_root.iterdir() if p.is_dir())
            if split_root.is_dir() else []
        )
        for anomaly_dir in anomaly_dirs:
            masks = (
                _mask_index(mvtec_root / "ground_truth" / anomaly_dir.name)
                if split == "test" else {}
            )
            for image_path in _list_images(anomaly_dir):
                mask_path = masks.pop(image_path.stem, None)
                if mask_path is not None:
                    used_masks.add(mask_path)
                image_rel = image_path.relative_to(mvtec_root)
                mask_rel = (
                    mask_path.relative_to(mvtec_root)
                    if mask_path is not None else None
                )
                tasks.append((
                    str(image_path),
                    str(mask_path) if mask_path is not None else None,
                    str(image_rel),
                    str(mask_rel) if mask_rel is not None else None,
                    str(fake_root),
                    (low, high),
                    num_variants,
                    config,
                    base_seed + len(tasks) * 1000003,
                ))

    # 2. 原图 + 变体并行处理（每个任务独立写盘，互不冲突）
    _run_tasks(tasks, workers, desc=f"fake {mvtec_root.name}")

    # 3. 没有对应 test 图像的 mask：原样拷贝，保持原始结构
    ground_truth_root = mvtec_root / "ground_truth"
    if ground_truth_root.is_dir():
        for anomaly_dir in sorted(p for p in ground_truth_root.iterdir() if p.is_dir()):
            for mask_path in _list_images(anomaly_dir):
                if mask_path in used_masks:
                    continue
                _copy_file(
                    mask_path,
                    fake_root / mask_path.relative_to(mvtec_root),
                )


def main():
    parser = argparse.ArgumentParser(description="生成随机缩放+旋转+模糊+低分辨率等增广的 MVTec 假数据")
    parser.add_argument("--mvtec_root", type=str, help="MVTec 类别目录，如 mvtec/bottle")
    parser.add_argument("--fake_root", type=str, help="假数据输出目录")
    parser.add_argument("--scales", type=float, nargs=2, default=(0.4, 0.8),
                        metavar=("LOW", "HIGH"), help="缩放范围，默认 0.4 0.8")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    parser.add_argument("--variants", type=int, default=NUM_VARIANTS,
                        help=f"每张原图生成的变体数量，默认 {NUM_VARIANTS}")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                        help=f"并行进程/线程数，默认 {DEFAULT_WORKERS}")
    parser.add_argument("--rotation", type=float, default=MAX_ROTATION,
                        metavar="DEG", help=f"旋转角度范围 ±DEG，默认 {MAX_ROTATION}")
    parser.add_argument("--perspective", type=float, default=MAX_PERSPECTIVE,
                        metavar="RATIO", help=f"透视抖动比例上限，默认 {MAX_PERSPECTIVE}")
    parser.add_argument("--perspective-prob", type=float, default=PERSPECTIVE_PROB,
                        help=f"透视触发概率，默认 {PERSPECTIVE_PROB}")
    parser.add_argument("--downsample", type=float, nargs=2,
                        default=(1.0, MAX_DOWNSAMPLE), metavar=("MIN", "MAX"),
                        help=f"低分辨率退化倍数范围，默认 1.0 {MAX_DOWNSAMPLE}")
    parser.add_argument("--downsample-prob", type=float, default=DOWNSAMPLE_PROB,
                        help=f"低分辨率退化触发概率，默认 {DOWNSAMPLE_PROB}")
    parser.add_argument("--blur-prob", type=float, default=BLUR_PROB,
                        help=f"模糊触发概率，默认 {BLUR_PROB}")
    parser.add_argument("--gaussian-blur", type=float, nargs=2,
                        default=GAUSSIAN_BLUR_RANGE, metavar=("MIN", "MAX"),
                        help=f"高斯模糊 sigma 范围，默认 {GAUSSIAN_BLUR_RANGE}")
    parser.add_argument("--motion-blur", type=int, nargs=2,
                        default=MOTION_BLUR_RANGE, metavar=("MIN", "MAX"),
                        help=f"运动模糊长度范围，默认 {MOTION_BLUR_RANGE}")
    parser.add_argument("--photometric-prob", type=float, default=PHOTOMETRIC_PROB,
                        help=f"光度增广触发概率，默认 {PHOTOMETRIC_PROB}")
    parser.add_argument("--brightness", type=float, nargs=2,
                        default=BRIGHTNESS_RANGE, metavar=("MIN", "MAX"),
                        help=f"亮度系数范围，默认 {BRIGHTNESS_RANGE}")
    parser.add_argument("--contrast", type=float, nargs=2,
                        default=CONTRAST_RANGE, metavar=("MIN", "MAX"),
                        help=f"对比度系数范围，默认 {CONTRAST_RANGE}")
    parser.add_argument("--gamma", type=float, nargs=2,
                        default=GAMMA_RANGE, metavar=("MIN", "MAX"),
                        help=f"gamma 范围，默认 {GAMMA_RANGE}")
    parser.add_argument("--noise-prob", type=float, default=NOISE_PROB,
                        help=f"噪声触发概率，默认 {NOISE_PROB}")
    parser.add_argument("--noise-sigma", type=float, nargs=2,
                        default=NOISE_SIGMA_RANGE, metavar=("MIN", "MAX"),
                        help=f"高斯噪声 sigma 范围，默认 {NOISE_SIGMA_RANGE}")
    parser.add_argument("--jpeg-prob", type=float, default=JPEG_PROB,
                        help=f"JPEG 压缩触发概率，默认 {JPEG_PROB}")
    parser.add_argument("--jpeg-quality", type=int, nargs=2,
                        default=JPEG_QUALITY_RANGE, metavar=("MIN", "MAX"),
                        help=f"JPEG quality 范围，默认 {JPEG_QUALITY_RANGE}")
    parser.add_argument("--background-noise", type=float, default=BACKGROUND_NOISE_SIGMA,
                        help=f"填充背景的噪声 sigma，默认 {BACKGROUND_NOISE_SIGMA}")
    args = parser.parse_args()

    try:
        config = AugmentConfig(
            rotation=args.rotation,
            perspective=args.perspective,
            perspective_prob=args.perspective_prob,
            downsample=tuple(args.downsample),
            downsample_prob=args.downsample_prob,
            blur_prob=args.blur_prob,
            gaussian_blur=tuple(args.gaussian_blur),
            motion_blur=tuple(args.motion_blur),
            photometric_prob=args.photometric_prob,
            brightness=tuple(args.brightness),
            contrast=tuple(args.contrast),
            gamma=tuple(args.gamma),
            noise_prob=args.noise_prob,
            noise_sigma=tuple(args.noise_sigma),
            jpeg_prob=args.jpeg_prob,
            jpeg_quality=tuple(args.jpeg_quality),
            background_noise=args.background_noise,
        )
    except ValueError as error:
        parser.error(str(error))

    generate_mvtec_fake(
        args.mvtec_root,
        args.fake_root,
        tuple(args.scales),
        seed=args.seed,
        num_variants=args.variants,
        workers=args.workers,
        augment_config=config,
    )


if __name__ == "__main__":
    main()
