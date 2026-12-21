"""Spherical-harmonics normal relighting for the 3D-swapped face ROI.

Degree-2 basis order (9 bands), matching the phase-6 contract::

    Y(n) = [1, nx, ny, nz, nx*ny, nx*nz, ny*nz, nx^2 - ny^2, 3*nz^2 - 1]

The degree-1 fallback keeps the first four bands ``[1, nx, ny, nz]``.
Lighting coefficients are per-channel (BGR), solved with Tikhonov
regularisation ``lambda = 0.05`` on pure-skin samples, and the applied
irradiance ratio is clipped to ``[0.62, 1.48]``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FULL_BAND_COUNT = 9
FALLBACK_BAND_COUNT = 4
DEFAULT_REG_LAMBDA = 0.05
DEFAULT_EMA_ALPHA = 0.35
DEFAULT_MIN_SAMPLES = 96
DEFAULT_MAX_SAMPLES = 512
DEFAULT_MAX_CONDITION = 1.0e3
DEFAULT_RATIO_MIN = 0.62
DEFAULT_RATIO_MAX = 1.48
DEFAULT_MIN_LUMA = 30.0
DEFAULT_MAX_LUMA = 245.0
DEFAULT_MIN_IRRADIANCE = 4.0

_BGR_LUMA = np.array([0.114, 0.587, 0.299], dtype=np.float32)


@dataclass(slots=True)
class SHLightingFit:
    """Estimated SH lighting for one image/observation."""

    coefficients: np.ndarray
    degree: int
    sample_count: int
    condition: float
    fell_back: bool = False
    reason: str = ""


def _normalize_normals(normals: np.ndarray) -> np.ndarray:
    vectors = np.asarray(normals, dtype=np.float32)
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    normalized = np.divide(
        vectors,
        np.maximum(lengths, np.float32(1e-8)),
        out=np.zeros_like(vectors, dtype=np.float32),
    )
    invalid = (~np.isfinite(vectors).all(axis=-1)) | (lengths[..., 0] <= 1e-8)
    if np.any(invalid):
        normalized = np.where(
            invalid[..., None],
            np.array([0.0, 0.0, 1.0], dtype=np.float32),
            normalized,
        )
    return normalized


def sh_basis(normals: np.ndarray, degree: int = 2) -> np.ndarray:
    """Evaluate the SH basis, returning shape ``normals.shape[:-1] + (K,)``.

    ``degree=2`` gives 9 bands in the exact contract order; ``degree=1`` gives
    the first 4 bands.  Inputs are normalised defensively so non-unit normals
    cannot bias the irradiance ratio.
    """
    if degree not in (1, 2):
        raise ValueError("degree must be 1 or 2")
    vectors = np.asarray(normals, dtype=np.float32)
    if vectors.ndim < 1 or vectors.shape[-1] != 3:
        raise ValueError("normals must have shape (..., 3)")
    n = _normalize_normals(vectors)
    nx, ny, nz = n[..., 0], n[..., 1], n[..., 2]
    bands = [
        np.ones_like(nx),
        nx,
        ny,
        nz,
    ]
    if degree == 2:
        bands.extend(
            (
                nx * ny,
                nx * nz,
                ny * nz,
                nx * nx - ny * ny,
                3.0 * nz * nz - 1.0,
            )
        )
    return np.stack(bands, axis=-1).astype(np.float32, copy=False)


def _band_count(degree: int) -> int:
    if degree == 2:
        return FULL_BAND_COUNT
    if degree == 1:
        return FALLBACK_BAND_COUNT
    return 0


def _prepare_image_array(image: np.ndarray) -> tuple[np.ndarray, bool]:
    """Return float32 pixels in 0..255 and whether input was 0..1 normalised."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("image must be (H, W), (H, W, 1), (H, W, 3) or (H, W, 4)")
    unit_range = arr.dtype.kind == "f"
    if unit_range:
        finite = arr[np.isfinite(arr)]
        unit_range = bool(finite.size == 0 or (finite.min() >= -1e-3 and finite.max() <= 1.5))
    data = arr.astype(np.float32)
    if unit_range:
        data = data * np.float32(255.0)
    return data, unit_range


class SphericalHarmonicsRelighter:
    """Estimate and apply 9-band SH relighting from 3D surface normals."""

    def __init__(
        self,
        *,
        reg_lambda: float = DEFAULT_REG_LAMBDA,
        ema_alpha: float = DEFAULT_EMA_ALPHA,
        min_samples: int = DEFAULT_MIN_SAMPLES,
        max_samples: int = DEFAULT_MAX_SAMPLES,
        max_condition: float = DEFAULT_MAX_CONDITION,
        ratio_min: float = DEFAULT_RATIO_MIN,
        ratio_max: float = DEFAULT_RATIO_MAX,
        min_luma: float = DEFAULT_MIN_LUMA,
        max_luma: float = DEFAULT_MAX_LUMA,
        min_irradiance: float = DEFAULT_MIN_IRRADIANCE,
    ) -> None:
        if reg_lambda <= 0.0:
            raise ValueError("reg_lambda must be positive")
        if not 0.0 < ema_alpha <= 1.0:
            raise ValueError("ema_alpha must be in (0, 1]")
        if min_samples < 4:
            raise ValueError("min_samples must be at least 4")
        if max_samples < min_samples:
            raise ValueError("max_samples must be >= min_samples")
        if max_condition <= 0.0:
            raise ValueError("max_condition must be positive")
        if not 0.0 < ratio_min <= 1.0 <= ratio_max:
            raise ValueError("ratio bounds must satisfy 0 < min <= 1 <= max")
        if min_luma < 0.0 or max_luma <= min_luma:
            raise ValueError("invalid luma guard bounds")
        self.reg_lambda = float(reg_lambda)
        self.ema_alpha = float(ema_alpha)
        self.min_samples = int(min_samples)
        self.max_samples = int(max_samples)
        self.max_condition = float(max_condition)
        self.ratio_min = float(ratio_min)
        self.ratio_max = float(ratio_max)
        self.min_luma = float(min_luma)
        self.max_luma = float(max_luma)
        self.min_irradiance = float(min_irradiance)

        self._target: np.ndarray | None = None
        self._target_degree = 0
        self._donor: np.ndarray | None = None
        self._donor_degree = 0
        self.last_target_fit: SHLightingFit | None = None
        self.last_donor_fit: SHLightingFit | None = None
        self.last_fallback_reason = ""

    # -- state ---------------------------------------------------------
    def reset(self) -> None:
        self._target = None
        self._target_degree = 0
        self._donor = None
        self._donor_degree = 0
        self.last_target_fit = None
        self.last_donor_fit = None
        self.last_fallback_reason = ""

    @property
    def target_coefficients(self) -> np.ndarray | None:
        return None if self._target is None else self._target.copy()

    @property
    def donor_coefficients(self) -> np.ndarray | None:
        return None if self._donor is None else self._donor.copy()

    @property
    def target_degree(self) -> int:
        return self._target_degree

    @property
    def donor_degree(self) -> int:
        return self._donor_degree

    @property
    def has_lighting(self) -> bool:
        return self._target is not None and self._donor is not None

    # -- sampling / solving -------------------------------------------
    def _collect_samples(
        self,
        image: np.ndarray,
        normals: np.ndarray,
        skin_mask: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        try:
            data, _ = _prepare_image_array(image)
            normal_arr = np.asarray(normals, dtype=np.float32)
            normal_arr = normal_arr.reshape(-1, 3)
        except ValueError:
            return None
        if normal_arr.shape[0] != data.shape[0] * data.shape[1]:
            return None
        colors = data.reshape(-1, 3)
        finite = np.isfinite(colors).all(axis=1) & np.isfinite(normal_arr).all(axis=1)
        lengths = np.linalg.norm(normal_arr, axis=1)
        finite &= lengths > 1e-6
        luma = colors @ _BGR_LUMA
        valid = finite & (luma >= self.min_luma) & (colors.max(axis=1) <= self.max_luma)
        if skin_mask is not None:
            mask_arr = np.asarray(skin_mask)
            if mask_arr.shape[:2] != data.shape[:2]:
                return None
            mask_flat = mask_arr.reshape(-1)
            if mask_arr.dtype == np.uint8:
                skin = mask_flat > 127
            else:
                skin = mask_flat.astype(np.float32) > 0.5
            valid &= skin
        valid_indices = np.flatnonzero(valid)
        count = len(valid_indices)
        if count == 0:
            return None
        if count > self.max_samples:
            picks = np.linspace(0, count - 1, self.max_samples, dtype=np.intp)
            valid_indices = valid_indices[picks]
        samples = normal_arr[valid_indices]
        samples = _normalize_normals(samples)
        return samples, colors[valid_indices]

    def _solve(
        self,
        design: np.ndarray,
        colors: np.ndarray,
    ) -> np.ndarray:
        """Solve using the float64 basis already checked for conditioning."""
        target = colors.astype(np.float64)
        gram = design.T @ design
        gram.flat[:: gram.shape[0] + 1] += self.reg_lambda
        rhs = design.T @ target
        try:
            coefficients = np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError:
            coefficients = np.linalg.lstsq(gram, rhs, rcond=None)[0]
        if not np.isfinite(coefficients).all():
            coefficients = np.linalg.lstsq(gram, rhs, rcond=None)[0]
        return coefficients.astype(np.float32)

    @staticmethod
    def _condition(design: np.ndarray) -> float:
        try:
            singular = np.linalg.svd(design, compute_uv=False)
        except np.linalg.LinAlgError:
            return float("inf")
        if singular.size == 0 or not np.isfinite(singular).all():
            return float("inf")
        top = float(singular[0])
        bottom = float(singular[-1])
        if top <= 0.0:
            return float("inf")
        if bottom <= 1e-12 * top:
            return float("inf")
        return top / bottom

    def fit(
        self,
        image: np.ndarray,
        normals: np.ndarray,
        skin_mask: np.ndarray | None = None,
    ) -> SHLightingFit | None:
        """Fit SH coefficients on pure-skin pixels.

        Falls back from 9-band to 4-band order-1 when fewer than 96 valid
        samples are available or the degree-2 design condition number exceeds
        ``1e3``.  Returns ``None`` when there are fewer than 4 valid samples
        (dark, overexposed or non-finite input), leaving the caller free to
        keep its previous estimate or apply an identity ratio.
        """
        samples = self._collect_samples(image, normals, skin_mask)
        if samples is None:
            self.last_fallback_reason = "no_valid_skin_samples"
            return None
        sample_normals, sample_colors = samples
        count = len(sample_normals)
        if count < 4:
            self.last_fallback_reason = "insufficient_samples"
            return None

        fallback = False
        reason = ""
        chosen_degree = 2
        chosen_condition = float("inf")
        coefficients: np.ndarray | None = None
        if count >= self.min_samples:
            design = sh_basis(sample_normals, 2).astype(np.float64)
            condition = self._condition(design)
            if np.isfinite(condition) and condition <= self.max_condition:
                candidate = self._solve(design, sample_colors)
                if np.isfinite(candidate).all():
                    coefficients = candidate
                    chosen_condition = condition
                else:
                    fallback = True
                    reason = "non_finite_solution"
            else:
                fallback = True
                reason = "ill_conditioned"
        else:
            fallback = True
            reason = "insufficient_samples"

        if coefficients is None:
            fallback = True
            chosen_degree = 1
            design = sh_basis(sample_normals, 1).astype(np.float64)
            chosen_condition = self._condition(design)
            coefficients = self._solve(design, sample_colors)
            if not np.isfinite(coefficients).all():
                mean_color = sample_colors.mean(axis=0).astype(np.float32)
                coefficients = np.zeros((FALLBACK_BAND_COUNT, 3), dtype=np.float32)
                coefficients[0] = mean_color
                reason = "ambient_fallback"

        self.last_fallback_reason = reason
        return SHLightingFit(
            coefficients=coefficients,
            degree=chosen_degree,
            sample_count=count,
            condition=float(chosen_condition),
            fell_back=fallback,
            reason=reason,
        )

    def _smooth(
        self,
        previous: np.ndarray | None,
        previous_degree: int,
        fit: SHLightingFit,
    ) -> np.ndarray:
        full = np.zeros((FULL_BAND_COUNT, 3), dtype=np.float32)
        full[: fit.coefficients.shape[0]] = fit.coefficients
        if previous is None or previous_degree != fit.degree:
            return full
        blended = self.ema_alpha * full + (1.0 - self.ema_alpha) * previous
        return blended.astype(np.float32, copy=False)

    def update_target(
        self,
        image: np.ndarray,
        normals: np.ndarray,
        skin_mask: np.ndarray | None = None,
    ) -> SHLightingFit | None:
        """Fit target lighting and smooth ``L_target`` with EMA ``alpha=0.35``."""
        fit = self.fit(image, normals, skin_mask)
        if fit is None:
            return None
        self._target = self._smooth(self._target, self._target_degree, fit)
        self._target_degree = fit.degree
        self.last_target_fit = fit
        return fit

    def update_donor(
        self,
        image: np.ndarray,
        normals: np.ndarray,
        skin_mask: np.ndarray | None = None,
    ) -> SHLightingFit | None:
        """Fit donor lighting and smooth ``L_donor`` with the same EMA helper."""
        fit = self.fit(image, normals, skin_mask)
        if fit is None:
            return None
        self._donor = self._smooth(self._donor, self._donor_degree, fit)
        self._donor_degree = fit.degree
        self.last_donor_fit = fit
        return fit

    # -- application ---------------------------------------------------
    def light_ratio(
        self,
        target_normals: np.ndarray,
        donor_normals: np.ndarray,
    ) -> np.ndarray:
        """Per-channel irradiance ratio ``I_target / I_donor`` in ratio bounds."""
        t_normals = np.asarray(target_normals, dtype=np.float32)
        d_normals = np.asarray(donor_normals, dtype=np.float32)
        if t_normals.shape[-1] != 3 or d_normals.shape[-1] != 3:
            raise ValueError("normals must end with 3 components")
        shape = np.broadcast_shapes(t_normals.shape[:-1], d_normals.shape[:-1])
        if self._target is None or self._donor is None:
            return np.ones((*shape, 3), dtype=np.float32)
        t_basis = sh_basis(np.broadcast_to(t_normals, (*shape, 3)), self._target_degree)
        # Live V2 projects both lighting fits onto the same current surface.
        # Share only within this call. A later frame may reuse the array storage.
        if t_normals is d_normals and self._target_degree == self._donor_degree:
            d_basis = t_basis
        else:
            d_basis = sh_basis(np.broadcast_to(d_normals, (*shape, 3)), self._donor_degree)
        target_irradiance = t_basis @ self._target[: _band_count(self._target_degree)]
        donor_irradiance = d_basis @ self._donor[: _band_count(self._donor_degree)]
        target_irradiance = np.nan_to_num(
            target_irradiance, nan=0.0, posinf=0.0, neginf=0.0,
        )
        donor_irradiance = np.nan_to_num(
            donor_irradiance, nan=0.0, posinf=0.0, neginf=0.0,
        )
        target_irradiance = np.maximum(target_irradiance, 0.0)
        floor = np.float32(self.min_irradiance)
        ratio = target_irradiance / np.maximum(donor_irradiance, floor)
        ratio = np.where(donor_irradiance > floor, ratio, np.float32(1.0))
        ratio = np.nan_to_num(ratio, nan=1.0, posinf=self.ratio_max, neginf=self.ratio_min)
        ratio = np.clip(ratio, self.ratio_min, self.ratio_max)
        return ratio.astype(np.float32, copy=False)

    def apply(
        self,
        swap_image: np.ndarray,
        target_normals: np.ndarray,
        donor_normals: np.ndarray,
        mask: np.ndarray | None = None,
        *,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        """Relight ``swap_image`` with the current target/donor SH estimates."""
        swap = np.asarray(swap_image)
        if swap.ndim not in (2, 3):
            raise ValueError("swap_image must be 2-D or 3-D")
        data, unit_range = _prepare_image_array(swap)
        data = np.nan_to_num(data, nan=0.0, posinf=255.0, neginf=0.0)
        h, w = data.shape[:2]
        ratio = self.light_ratio(target_normals, donor_normals)
        if ratio.shape[:2] != (h, w):
            ratio = np.ones((h, w, 3), dtype=np.float32)
        if mask is not None:
            mask_arr = np.asarray(mask)
            if mask_arr.ndim == 3 and mask_arr.shape[2] == 1:
                mask_arr = mask_arr[:, :, 0]
            if mask_arr.shape == (h, w):
                m = mask_arr.astype(np.float32)
                if mask_arr.dtype == np.uint8:
                    m = m * np.float32(1.0 / 255.0)
                m = np.nan_to_num(np.clip(m, 0.0, 1.0), nan=0.0)
                ratio = 1.0 + (ratio - 1.0) * m[:, :, None]
        relit = data * ratio
        relit = np.nan_to_num(relit, nan=0.0, posinf=255.0, neginf=0.0)
        relit = np.clip(relit, 0.0, 255.0)
        if unit_range:
            relit = relit * np.float32(1.0 / 255.0)
        if swap.ndim == 2:
            result = relit[:, :, 0]
        elif swap.shape[2] == 1:
            result = relit[:, :, :1]
        elif swap.shape[2] == 4:
            alpha = swap[:, :, 3].astype(np.float32)
            if not unit_range:
                alpha = np.clip(np.nan_to_num(alpha, nan=0.0), 0.0, 255.0)
            result = np.concatenate((relit, alpha[:, :, None]), axis=2)
        else:
            result = relit
        if swap.dtype.kind != "f":
            result = np.clip(np.rint(result), 0.0, 255.0).astype(swap.dtype)
        else:
            result = result.astype(swap.dtype, copy=False)
        if out is not None:
            if out.shape != result.shape:
                raise ValueError("out must match the relit image shape")
            np.copyto(out, result, casting="unsafe")
            return out
        return result

    def relight(
        self,
        swap_image: np.ndarray,
        target_normals: np.ndarray,
        donor_normals: np.ndarray,
        mask: np.ndarray | None = None,
        *,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        """Alias for :meth:`apply` with a descriptive entry-point name."""
        return self.apply(swap_image, target_normals, donor_normals, mask, out=out)
