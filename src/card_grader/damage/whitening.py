from dataclasses import dataclass, replace
import math
from typing import Literal

import cv2
import numpy as np

from card_grader.damage.damage_regions import DamageRegion

@dataclass(frozen=True)
class WhiteningProfile:
    layout: str
    method: str
    hue_range: tuple[int, int] | None
    reference_min_saturation: int
    reference_max_saturation: int
    reference_min_value: int
    min_lightness_increase: float
    min_saturation_drop: float | None
    max_candidate_saturation: int
    always_provisional: bool = False


WHITENING_PROFILES = {
    "blue": WhiteningProfile(
        "blue", "blue_back_whitening_v1", (90, 150),
        45, 255, 20, 14.0, 35.0, 115,
    ),
    "yellow": WhiteningProfile(
        "yellow", "yellow_front_whitening_v1", (12, 40),
        115, 255, 100, 5.0, 55.0, 115,
    ),
    "silver": WhiteningProfile(
        "silver", "silver_front_whitening_v1", None,
        0, 110, 100, 18.0, None, 65, always_provisional=True,
    ),
}


def _reference_mask(hsv: np.ndarray, profile: WhiteningProfile) -> np.ndarray:
    hue, saturation, value = cv2.split(hsv)
    mask = (
        (saturation >= profile.reference_min_saturation)
        & (saturation <= profile.reference_max_saturation)
        & (value >= profile.reference_min_value)
    )
    if profile.hue_range is not None:
        lower, upper = profile.hue_range
        mask &= (hue >= lower) & (hue <= upper)
    return mask


def is_near_grayscale(image: np.ndarray) -> bool:
    return bool(np.mean(np.ptp(image, axis=2) <= 2) >= 0.98)


@dataclass(frozen=True)
class WhiteningResult:
    mask: np.ndarray
    metrics: dict
    evaluated_mask: np.ndarray | None = None


def _mad(values: np.ndarray) -> float:
    return float(np.median(np.abs(values - np.median(values))))


CornerWhiteningVersion = Literal["v1", "v2"]


def corner_whitening_method(layout: str, version: CornerWhiteningVersion) -> str:
    profile = WHITENING_PROFILES.get(layout)
    method = profile.method if profile else "corner_whitening_v1"
    return method if version == "v1" else method.removesuffix("_v1") + "_v2"


def _local_stats(
    values: np.ndarray, valid: np.ndarray, radius: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate local reference using only real, eligible card pixels."""
    ksize = (2 * radius + 1, 2 * radius + 1)
    weights = valid.astype(np.float32)
    support = cv2.boxFilter(weights, -1, ksize, borderType=cv2.BORDER_CONSTANT)
    denominator = np.maximum(support, 1e-6)
    mean = cv2.boxFilter(values * weights, -1, ksize,
                         borderType=cv2.BORDER_CONSTANT) / denominator
    second = cv2.boxFilter(values * values * weights, -1, ksize,
                           borderType=cv2.BORDER_CONSTANT) / denominator
    return mean, np.sqrt(np.maximum(second - mean * mean, 0)), support


def _components(raw: np.ndarray, minimum: int) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        raw.astype(np.uint8), connectivity=8
    )
    keep = np.zeros(count, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= minimum
    return keep[labels]


def _reflection_mask(region, mask):
    """Separate thin boundary streaks continuing into a bright exterior."""
    rejected = np.zeros_like(mask)
    if not mask.any():
        return rejected
    rgb = region.crop.image
    exterior = region.roi_mask & ~region.card_mask
    bright = exterior & (rgb.min(axis=2) >= 175) & (np.ptp(rgb, axis=2) <= 45)
    if not bright.any():
        return rejected
    adjacent = cv2.dilate(bright.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    sizes = stats[:, cv2.CC_STAT_AREA]
    boundary = np.bincount(labels[region.boundary_mask], minlength=count)
    continuing = np.bincount(labels[adjacent], minlength=count)
    span = stats[:, 2:4].max(axis=1)
    # Never discard isolated micro defects, deep chips or an entire bright patch.
    dubious = ((span >= 18) & (sizes <= 2.5 * span) &
               (boundary >= 0.95 * sizes) & (continuing >= 0.8 * sizes))
    dubious[0] = False
    return dubious[labels]


def _silver_glare_mask(region, white, scale, reference_median):
    """Separate long highlights that cross the card outline from isolated chips."""
    exterior = region.roi_mask & ~region.card_mask
    bright = region.roi_mask & (white >= max(225., reference_median + 25))
    spill = bright & exterior
    if not spill.any() or spill.sum() >= .5 * exterior.sum():
        return np.zeros_like(bright)

    # Label only the interior. Otherwise a bright background can connect
    # several unrelated defects and make them look like one long reflection.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (bright & region.analysis_mask).astype(np.uint8), connectivity=8
    )
    touching = cv2.dilate(spill.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    contact = np.bincount(labels[touching], minlength=count)
    span = stats[:, 2:4].max(axis=1)
    thickness = stats[:, 2:4].min(axis=1)
    streak = ((span >= 18 * scale) & (span >= 3 * thickness)
              & (contact >= max(4, round(6 * scale))))
    streak[0] = False
    return streak[labels]


def _silver_seed_mask(region, white, scale):
    reference = region.reference_mask
    median, high, tail = np.percentile(white[reference], [50, 99, 99.8])
    threshold = 0.
    if high - median >= 25:
        threshold = min(250., high + 15)
        # Repeated, disconnected glints in the reference are stronger
        # evidence of foil than a single bright patch or lighting gradient.
        flecks = reference & (white >= median + 23)
        _, _, stats, _ = cv2.connectedComponentsWithStats(flecks.astype(np.uint8), connectivity=8)
        if reference.sum() >= 500 and np.count_nonzero(stats[1:, cv2.CC_STAT_AREA] >= 2) >= 5:
            threshold = min(250., tail + 15)
    return (white >= threshold) & ~_silver_glare_mask(region, white, scale, median)


def _front_glints(region, mask, white, value, evaluated, scale):
    """Flag small, tinted highlights on textured fronts or a repeating rim."""
    rejected = np.zeros_like(mask)
    ref = white[region.reference_mask]
    if not mask.any() or ref.size < 64:
        return rejected
    median, high = np.percentile(ref, [50, 99])
    textured = False
    if high - median >= 25:
        flecks = region.reference_mask & (white >= median + 25)
        _, _, stats, _ = cv2.connectedComponentsWithStats(flecks.astype(np.uint8), connectivity=8)
        textured = np.count_nonzero(stats[1:, cv2.CC_STAT_AREA] >= 2) >= 5

    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    radius = max(12, round(45 * scale))
    for i in range(1, count):
        x, y, w, h, area = map(int, stats[i])
        if area > max(4, 12 * scale**2) or max(w, h) > max(3, 5 * scale):
            continue
        box = np.s_[y:y+h, x:x+w]
        component = labels[box] == i
        core = white[box][component]
        tint = value[box][component] - core
        # Protect near-neutral cores and strong isolated white chips.
        peak = core.max()
        if peak >= 220 or tint.min() < 12:
            continue
        if textured and peak <= high + 45:
            rejected[box] |= component
            continue
        # A run of equally bright, strongly tinted pixels along the rim
        # can survive the local-contrast check as several tiny fragments.
        if tint.min() < 40 or area > 6 or not region.boundary_mask[box][component].any():
            continue
        near = np.s_[max(0, y-radius):y+h+radius, max(0, x-radius):x+w+radius]
        peers = evaluated[near] & (white[near] >= peak - 10)
        if peers.sum() >= 4 * area:
            _, _, groups, _ = cv2.connectedComponentsWithStats(peers.astype(np.uint8), connectivity=8)
            if np.count_nonzero(groups[1:, cv2.CC_STAT_AREA] >= 2) >= 3:
                rejected[box] |= component
    return rejected


def _yellow_rim_chips(region, band):
    """Recover isolated tinted highlights that lose contrast at the cut edge."""
    empty = np.zeros_like(band)
    if not band.any() or not region.reference_mask.any():
        return empty
    rgb = region.crop.image
    white = rgb.min(axis=2).astype(np.float32)
    value = rgb.max(axis=2).astype(np.float32)
    # Compare against a ring of measured pixels. A continuous bright outline
    # or repeated print will have a competing peak outside the chip itself.
    ring = np.ones((23, 23), np.uint8)
    ring[7:16, 7:16] = 0
    peak = white - cv2.dilate(white * band, ring)
    possible = band & (peak >= 20) & (white >= .60 * value)
    if not np.any(possible & (peak >= 28)):
        return empty
    local_w, _, support = _local_stats(white, band, 14)
    local_v, _, _ = _local_stats(value, band, 14)
    possible &= ((support >= .12) & (local_v - local_w > 70)
                 & (white - local_w >= 28) & (value >= local_v - 20))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        possible.astype(np.uint8), connectivity=8)
    area = stats[:, cv2.CC_STAT_AREA]
    keep = (area >= 2) & (area <= 20)
    keep &= np.bincount(labels[peak >= 28], minlength=count) > 0
    keep &= np.bincount(labels[region.boundary_mask], minlength=count) > 0
    keep[0] = False
    return keep[labels]


def _blue_streaks(region, mask, white):
    """Find tiny fragments of a thin highlight extending into the reference."""
    reference = region.reference_mask
    if not reference.any() or not mask.any():
        return np.zeros_like(mask)
    background = np.median(white[reference])
    trace = (region.card_mask & (white > background + 14)
             & (white - cv2.blur(white, (9, 9)) > 12))
    count, lines, stats, _ = cv2.connectedComponentsWithStats(trace.astype(np.uint8), connectivity=8)
    span = stats[:, 2:4].max(axis=1)
    thin = ((span >= 10) & (stats[:, 4] <= 3 * span)
            & (np.bincount(lines[reference], minlength=count) >= 4))
    thin[0] = False
    hits = np.unique(lines[mask & thin[lines]])
    if not hits.size:
        return np.zeros_like(mask)
    n, pieces, info, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    excluded = np.zeros(n, bool)
    rim = np.bincount(pieces[region.boundary_mask], minlength=n)
    for line in hits:
        ids = np.unique(pieces[(lines == line) & mask])
        if len(ids) >= 2 and not rim[ids].any() and info[ids, 4].max() <= 6:
            excluded[ids] = True
    return excluded[pieces]


def _slab_artifacts(region: DamageRegion, candidates: np.ndarray, layout: str,
                    evaluated: np.ndarray, trace=None) -> np.ndarray:
    """Find edge halos and diffuse colour shifts in an assembled V2 mask."""
    exterior = region.roi_mask & ~region.card_mask
    if not candidates.any() or not exterior.any():
        return np.zeros_like(candidates)

    # Match pixels at similar depth, including around curved corners. Never
    # compare against the holder or a neighbouring strip of the printed art.
    distance = cv2.distanceTransform((~exterior).astype(np.uint8), cv2.DIST_L2, 3)
    band = evaluated
    scale = max(.5, float(np.percentile(distance[band], 95)) / 12)
    depth = np.minimum(12, np.floor(distance / max(1., scale))).astype(np.int32)
    rgb = region.crop.image
    white = rgb.min(axis=2).astype(np.float32)
    value = rgb.max(axis=2).astype(np.float32)
    # A shift towards grey alone is weak evidence on a dark blue border.
    # A white chip also raises the brightest channel relative to the print.
    signal = white if layout != "blue" else .5 * (white + value)
    radius = max(8, min(max(band.shape), round(18 * scale)))
    contrast = np.zeros_like(signal)
    supported = np.zeros_like(band)
    for level in np.unique(depth[candidates]):
        ring = band & (depth == level)
        avg, noise, support = _local_stats(signal, ring, radius)
        contrast[ring] = (signal - avg - noise)[ring]
        supported[ring] = (support[ring] * (2 * radius + 1)**2 >= 6)

    # Keep local peaks with neutral cores, plus very bright chips extending
    # well inside the card even when they fill the comparison window.
    neutral = white >= .70 * value
    peak = neutral & (contrast >= 18)
    # A faint interior chip may have only a few pixels of evidence.
    # Do not impose the full rim contrast requirement away from the edge.
    peak |= ~region.boundary_mask & (white >= .85 * value) & (contrast >= 10)
    deep = ~region.boundary_mask & (white >= 180) & (white >= .85 * value)
    seeds = candidates & (peak | deep | ~supported)
    if layout == "silver" and region.reference_mask.any() and np.array_equal(band, region.analysis_mask):
        seeds &= _silver_seed_mask(region, white, scale) | ~supported
    adjacent = cv2.dilate(seeds.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    retained = seeds | (candidates & adjacent & (contrast >= 6))
    if trace is not None:
        trace["slab_contrast"] = candidates & ~retained
    retained = _components(retained, 2)
    if trace is not None:
        trace["slab_size"] = candidates & ~retained & ~trace["slab_contrast"]
    if layout in {"yellow", "silver"}:
        retained &= ~_front_glints(region, retained, white, value, evaluated, scale)
    elif layout == "blue" and np.array_equal(evaluated, region.analysis_mask):
        retained &= ~_blue_streaks(region, retained, white)
    return candidates & ~retained


def _filter_candidates(region, layout, slab, evaluated, base, expansion, micro, *, minimum=2, trace=None):
    """Filter once after assembly so segment seams cannot split a chip."""
    candidates = base | expansion | micro
    reflections = _reflection_mask(region, candidates)
    excluded = reflections
    if slab:
        artifacts = _slab_artifacts(region, candidates & ~reflections, layout, evaluated, trace=trace)
        excluded = reflections | artifacts
        if layout == "yellow" and np.array_equal(evaluated, region.analysis_mask):
            additions = _yellow_rim_chips(region, evaluated) & ~(candidates & ~excluded)
            # Classify recovered pixels as micro only, even when the ordinary
            # contrast filter discarded an earlier candidate at this location.
            additions = _components(additions & ~reflections, minimum)
            base = base & ~additions
            expansion = expansion & ~additions
            micro = micro | additions
            artifacts &= ~additions
            excluded = reflections | artifacts
    if trace is not None:
        trace.update(reflection=reflections, slab_filter=excluded & ~reflections)
    keep = ~excluded
    return (base & keep, expansion & keep, micro & keep, int(reflections.sum()),
            int(artifacts.sum()) if slab else 0)


def _sensitive_candidates(
    region: DamageRegion, profile: WhiteningProfile, lightness: np.ndarray,
    saturation: np.ndarray, usable: np.ndarray, raw: np.ndarray, base: np.ndarray,
    explicit_min_area: int | None,
    *, source_scale: float | None = None, trace=None,
) -> tuple[np.ndarray, np.ndarray, str]:
    empty = np.zeros(base.shape, dtype=bool)
    if profile.layout == "silver":
        return empty, empty, "legacy_silver"

    analysis = region.analysis_mask & region.card_mask
    fitted = (region.boundary_fit or {}).get("status") == "fitted"
    # Without a verified outline, do not relax thresholds in the uncertain fringe.
    outside = region.roi_mask & ~region.card_mask
    # A bright background mixed into edge pixels is indistinguishable from
    # subtle whitening in a single photo. Keep V1 at this uncertain fringe.
    non_bright_background = (np.count_nonzero(outside) >= 32
                       and float(np.median(lightness[outside])) < 70.)
    full_band = fitted and non_bright_background
    eligible = analysis if full_band else analysis & ~region.boundary_mask
    # Scale the local window with the native crop. The usual crop covers
    # about 112 normalized units plus padding. This avoids
    # using the same fixed pixel window at very different resolutions.
    # Straight-edge windows use the local homography scale instead.
    radius = max(8, round(
        min(base.shape) * 0.18 if source_scale is None else 20. * source_scale
    ))
    local_l, noise_l, support = _local_stats(lightness, usable, radius)
    local_s, noise_s, _ = _local_stats(saturation, usable, radius)
    dl, ds = lightness - local_l, local_s - saturation
    supported = support >= 0.035
    # Absolute floors prevent relaxing the detector on perfectly uniform cards.
    l_floor, s_floor = (7., 15.) if profile.layout == "blue" else (4., 25.)
    weak = (eligible & supported
            & (dl >= np.maximum(l_floor, 1.8 * noise_l))
            & (ds >= np.maximum(s_floor, 1.8 * noise_s))
            & (saturation <= min(170, profile.max_candidate_saturation + 45)))

    # Grow only from accepted V1 components and only over connected weak pixels.
    # Bound the growth in source pixels (roughly four normalized card pixels).
    steps = max(1, round(
        min(base.shape) * 0.035 if source_scale is None else 4. * source_scale
    ))
    grown = base.copy()
    kernel = np.ones((3, 3), dtype=np.uint8)
    for _ in range(steps):
        neighbors = cv2.dilate(grown.astype(np.uint8), kernel).astype(bool)
        updated = grown | (neighbors & weak)
        if np.array_equal(updated, grown):
            break
        grown = updated
    expansion = grown & ~base

    # Independent micro defects need both local reference contrast and a
    # localized change relative to nearby card pixels (not the background).
    # A two-pixel minimum suppresses isolated one-pixel sensor noise.
    nearby = (analysis | usable) & region.card_mask & ~raw
    fine_radius = max(3, round(
        min(base.shape) * 0.045 if source_scale is None else 5. * source_scale
    ))
    nearby_l, _, near_support = _local_stats(lightness, nearby, fine_radius)
    nearby_s, _, _ = _local_stats(saturation, nearby, fine_radius)
    micro_raw = (eligible & supported & (near_support >= 0.15)
                 & (dl >= np.maximum(l_floor + 3., 2.5 * noise_l))
                 & (ds >= np.maximum(s_floor + 5., 2.5 * noise_s))
                 & (lightness - nearby_l >= l_floor)
                 & (nearby_s - saturation >= s_floor)
                 & (saturation <= min(155, profile.max_candidate_saturation + 30)))
    # A compact, low-saturation chip can fall below the normal saturation
    # drop on faded borders. Require strong local luminance contrast and
    # exclude the unreliable outer fringe and single-pixel noise.
    pale = (eligible & ~region.boundary_mask & supported & (near_support >= 0.4)
            & (saturation <= 42) & (nearby_s - saturation >= 12)
            & (ds >= np.maximum(12., 1.8 * noise_s))
            & (lightness - nearby_l >= 18.) & (dl >= np.maximum(18., 3. * noise_l)))
    micro_raw |= pale
    if trace is not None:
        trace.update(eligible=eligible, weak=weak, micro_raw=micro_raw, supported=supported)
    minimum = max(2, explicit_min_area or 2)
    micro = _components(micro_raw, minimum) & ~grown
    # Require each independent addition to be a real multi-pixel component,
    # not a single residual pixel left over after removing the grown mask.
    micro = _components(micro, minimum)
    return expansion, micro, "full_band" if full_band else "interior_only"


def detect_corner_whitening(
    region: DamageRegion, *, layout: str = "blue", min_component_area: int | None = None,
    version: CornerWhiteningVersion = "v1", slab: bool = False, edge_segment: bool = False, trace=None,
) -> WhiteningResult:
    """Use V1 by default for legacy callers, including edge segments."""
    if version not in ("v1", "v2"):
        raise ValueError("Unsupported corner whitening version")
    if min_component_area is not None and min_component_area < 1:
        raise ValueError("Minimum component area must be positive")

    if layout not in WHITENING_PROFILES:
        raise ValueError(f"Unsupported whitening layout: {layout}")
    profile = WHITENING_PROFILES[layout]
    image = region.crop.image
    analysis = region.analysis_mask
    reference = region.reference_mask
    empty = np.zeros(analysis.shape, dtype=bool)
    area = int(analysis.sum())
    ref_area = int(reference.sum())

    def unavailable(reason: str) -> WhiteningResult:
        metrics = {
            "status": "unavailable", "reason": reason,
            "analysis_pixels": area, "reference_pixels": ref_area,
            "whitening_ratio": None, "candidate_pixels": None,
            "component_count": None, "largest_component_area": None,
            "boundary_candidate_ratio": None,
        }
        if version == "v2":
            metrics["detector_version"] = version
        if layout != "blue":
            metrics["reference_layout"] = layout
        if profile.always_provisional:
            metrics["review_reasons"] = ["silver_reflection_ambiguity"]
            metrics["provisional"] = True
        return WhiteningResult(empty, metrics)

    if min(area, ref_area) < 64:
        return unavailable("insufficient_region_pixels")

    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    saturation = hsv[..., 1].astype(np.float32)

    usable = reference & _reference_mask(hsv, profile)
    fraction = float(usable.sum() / ref_area)
    recovered = False
    if slab and fraction < .60 and layout in ("blue", "yellow"):
        # Never borrow a reference from the artwork or another side.
        # Keep the original reference when possible, then try a fainter band.
        limits = (((17, 35), 75), ((17, 35), 30)) if layout == "yellow" else (
            ((98, 135), 32), ((98, 150), 10)
        )
        for hues, minimum in limits:
            relaxed = replace(profile, reference_min_saturation=minimum, hue_range=hues)
            alternate = reference & _reference_mask(hsv, relaxed)
            if (alternate.sum() >= .75 * ref_area
                    and _mad(hsv[..., 0][alternate].astype(float)) <= 5):
                usable = alternate
                fraction = float(usable.sum() / ref_area)
                recovered = True
                break
    silver_edge = slab and edge_segment and layout == "silver"
    shadow = False
    if silver_edge and fraction < .60 and np.mean(hsv[..., 2][reference] >= 100) >= .30:
        # Keep the chroma limit and require a mix of lit and shaded pixels.
        alternate = reference & _reference_mask(hsv, replace(profile, reference_min_value=55))
        if alternate.sum() >= .75 * ref_area:
            usable = alternate
            fraction = float(usable.sum() / ref_area)
            shadow = True
    if fraction < 0.60 or usable.sum() < 32:
        return unavailable(f"insufficient_{layout}_reference")

    lab = cv2.cvtColor(image.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    lightness = lab[..., 0]
    ref_l = float(np.median(lightness[usable]))
    ref_s = float(np.median(saturation[usable]))
    delta_l = max(profile.min_lightness_increase, 3.0 * 1.4826 * _mad(lightness[usable]))
    delta_s = (
        None if profile.min_saturation_drop is None
        else max(profile.min_saturation_drop, 3.0 * 1.4826 * _mad(saturation[usable]))
    )

    # Tinted plastic can compress chroma. Require stable hue and a
    # substantial fractional drop while retaining the lightness test.
    if recovered and delta_s is not None and delta_s >= ref_s:
        noise = _mad(saturation[usable])
        delta_s = max(10.0, 0.60 * ref_s, 2.0 * noise)
        if delta_s >= ref_s:
            return unavailable("insufficient_saturation_headroom")

    lighting_recovered = shadow
    if silver_edge and (shadow or ref_l + delta_l > 100):
        # A foil gradient can inflate MAD. Keep a conservative white floor
        # and require clear separation from the bright tail of the reference.
        threshold = max(90., ref_l + profile.min_lightness_increase,
                        float(np.percentile(lightness[usable], 95)) + 6)
        if threshold <= 97 and (shadow or ref_s <= 45):
            delta_l = threshold - ref_l
            lighting_recovered = True
        elif shadow:
            return unavailable("insufficient_lightness_headroom")
    if (slab and layout == "silver" and ref_l + delta_l > 100
            and ref_l <= 89 and ref_s <= 25 and _mad(lightness[usable]) <= 2.5):
        # On neutral silver only accept near-white pixels clearly above noise.
        delta_l = max(97 - ref_l, 4.4478 * _mad(lightness[usable]))
        lighting_recovered = True
    if layout != "blue" and ref_l + delta_l > 100.0:
        # A shadow across saturated yellow can inflate the global MAD.
        # Require a white candidate above the bright end of the local
        # reference, with a large chroma loss. Reject clipped references.
        if (not slab or layout != "yellow" or ref_s < 120
                or _mad(hsv[..., 0][usable].astype(float)) > 3
                or np.mean(hsv[..., 2][usable] >= 253) > .20):
            return unavailable("insufficient_lightness_headroom")
        threshold = max(85.0, float(np.percentile(lightness[usable], 90)) + 3)
        if threshold > 97:
            return unavailable("insufficient_lightness_headroom")
        delta_l = threshold - ref_l
        delta_s = max(delta_s, ref_s - 55)
        lighting_recovered = True
    if (layout != "blue" or recovered) and delta_s is not None and ref_s - delta_s < 0:
        return unavailable("insufficient_saturation_headroom")

    raw = (
        analysis
        & (lightness >= ref_l + delta_l)
        & (saturation <= profile.max_candidate_saturation)
    )
    if delta_s is not None:
        raw &= saturation <= ref_s - delta_s

    if trace is not None:
        trace.update(raw=raw, delta_l=lightness - ref_l, delta_s=ref_s - saturation,
                     low_light=lightness < ref_l + delta_l,
                     saturated=saturation > (min(profile.max_candidate_saturation, ref_s - delta_s)
                                              if delta_s is not None else profile.max_candidate_saturation))
    # Do not erode the mask: tiny defects along the border matter
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        raw.astype(np.uint8), connectivity=8
    )

    min_area = (max(2, math.ceil(0.001 * area))
        if min_component_area is None
        else min_component_area
    )
    
    sizes = stats[1:, cv2.CC_STAT_AREA]
    keep = np.zeros(count, dtype=bool)
    keep[1:] = sizes >= min_area
    mask = keep[labels]
    if version == "v2":
        base = mask.copy()
        expansion, micro, boundary_policy = _sensitive_candidates(
            region, profile, lightness, saturation, usable, raw, base,
            min_component_area, trace=trace,
        )
        base, expansion, micro, reflections, artifacts = _filter_candidates(
            region, layout, slab, analysis, base, expansion, micro,
            minimum=max(2, min_component_area or 2), trace=trace,
        )
        mask = base | expansion | micro
        _, _, final_stats, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=8
        )
        selected = final_stats[1:, cv2.CC_STAT_AREA]
    else:
        selected = sizes[keep[1:]]
    pixels = int(mask.sum())
    boundary_pixels = int((mask & region.boundary_mask).sum())
    metrics = {
        "status": "measured",
        "reason": None,
        "analysis_pixels": area,
        "reference_pixels": ref_area,
        f"{layout}_reference_fraction": fraction,
        "reference_lightness": ref_l,
        "reference_saturation": ref_s,
        "min_lightness_increase": delta_l,
        "min_saturation_drop": delta_s,
        "min_component_area": min_area,
        "candidate_pixels": pixels,
        "whitening_ratio": pixels / area,
        "component_count": int(selected.size),
        "largest_component_area": int(selected.max()) if selected.size else 0,
        "boundary_candidate_pixels": boundary_pixels,
        "boundary_candidate_ratio": boundary_pixels / pixels if pixels else 0.0,
        "mean_lightness_difference": float(np.mean(lightness[mask] - ref_l)) if pixels else None,
        "mean_saturation_difference": float(np.mean(ref_s - saturation[mask])) if pixels else None,
    }

    if version == "v2":
        metrics.update(
            detector_version=version,
            sensitive_boundary_policy=boundary_policy,
            micro_min_component_area=(None if layout == "silver" else max(2, min_component_area or 2)),
            sensitivity_mode="conservative_silver" if layout == "silver" else "local_hysteresis_micro",
            baseline_candidate_pixels=int(base.sum()),
            expanded_candidate_pixels=int(expansion.sum()),
            micro_candidate_pixels=int(micro.sum()),
        )
        reasons = []
        if slab:
            metrics["slab_artifact_excluded_pixels"] = artifacts
            if artifacts:
                reasons.append("possible_slab_artifacts_excluded")
        metrics["reflection_excluded_pixels"] = reflections
        if reflections:
            reasons.append("possible_exterior_reflection_excluded")
        if expansion.any() or micro.any():
            reasons.append("experimental_sensitive_candidates")
        if boundary_policy == "interior_only":
            reasons.append("sensitive_boundary_limited")
        if reasons:
            metrics["review_reasons"] = reasons
            metrics["provisional"] = True

    if lighting_recovered:
        metrics["slab_lighting_recovered"] = True
        metrics["provisional"] = True
        metrics.setdefault("review_reasons", []).append("slab_variable_lighting")
    if recovered:
        metrics["slab_reference_recovered"] = True
        metrics["provisional"] = True
        metrics.setdefault("review_reasons", []).append("slab_low_saturation_reference")
    # Keep the existing blue report schema, front results carry their profile
    if layout != "blue":
        metrics["reference_layout"] = layout
    if profile.always_provisional:
        metrics.setdefault("review_reasons", []).append("silver_reflection_ambiguity")
        metrics["provisional"] = True
    return WhiteningResult(mask, metrics)


def draw_whitening(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    overlay = image.copy()
    overlay[mask] = np.rint(0.35 * image[mask] + 0.65 * np.array([255, 0, 0])).astype(np.uint8)
    return overlay
