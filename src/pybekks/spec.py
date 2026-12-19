from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pybekks import _core

ModelTypeStr = Literal["bekk", "dbekk", "sbekk"]
InitValues = Literal["grid", "simple"] | ArrayLike | None

_MODEL_MAP: dict[ModelTypeStr, _core.ModelType] = {
    "bekk": _core.ModelType.Full,
    "dbekk": _core.ModelType.Diagonal,
    "sbekk": _core.ModelType.Scalar,
}


@dataclass(frozen=True)
class BEKKSpec:
    """Specification for a multivariate BEKK(1,1) volatility model.

    Supports all 6 BEKK(1,1) specifications:
    - ``"bekk"`` (full BEKK), symmetric or asymmetric
    - ``"dbekk"`` (diagonal BEKK), symmetric or asymmetric
    - ``"sbekk"`` (scalar BEKK), symmetric or asymmetric

    Parameters
    ----------
    model_type : {"bekk", "dbekk", "sbekk"}, default="bekk"
        BEKK parameterization.
    asymmetric : bool, default=False
        Whether to include the asymmetric leverage term (BEKK-A).
    init_values : {"grid", "simple"} or 1D array-like or None, default=None
        Starting value strategy (``None`` uses ``"grid"`` matching R's ``BEKKs``)
        or an explicit 1D parameter vector ``theta``.
    signs : 1D array-like or None, default=None
        Sign vector of length ``N`` for asymmetric models. Defaults to ``[-1, ..., -1]``
        (joint negative return shocks) when ``asymmetric=True`` and ``signs=None``.
    mean : {"zero", "constant", "vector_autoregression"}, default="zero"
        Conditional return mean estimated before the BEKK fit.
    lags : int or None, default=None
        Order of the vector autoregression (defaults to one lag).
    """

    model_type: ModelTypeStr = "bekk"
    asymmetric: bool = False
    init_values: InitValues = None
    signs: ArrayLike | None = None
    mean: Literal["zero", "constant", "vector_autoregression"] = "zero"
    lags: int | None = None

    def __post_init__(self) -> None:
        if self.mean not in ("zero", "constant", "vector_autoregression"):
            raise ValueError(f"Unsupported mean: {self.mean!r}. Choose 'zero', 'constant', or 'vector_autoregression'.")
        if self.mean == "vector_autoregression":
            if self.lags is None:
                object.__setattr__(self, "lags", 1)
            elif isinstance(self.lags, bool) or not isinstance(self.lags, (int, np.integer)) or self.lags < 1:
                raise ValueError("lags must be a positive integer.")
        elif self.lags is not None:
            raise ValueError("lags requires mean='vector_autoregression'.")
        if self.model_type not in _MODEL_MAP:
            raise ValueError(
                f"Unsupported model_type: {self.model_type!r}. Choose 'bekk', 'dbekk', or 'sbekk'."
            )
        if isinstance(self.init_values, str) and self.init_values not in ("grid", "simple"):
            raise ValueError(
                f"Unsupported init_values strategy: {self.init_values!r}. Use 'grid', 'simple', or an array."
            )
        if self.init_values is not None and not isinstance(self.init_values, str):
            arr = np.asarray(self.init_values, dtype=np.float64)
            if arr.ndim != 1:
                raise ValueError("Custom init_values must be a 1D parameter vector.")
        if self.signs is not None:
            s = np.asarray(self.signs, dtype=np.float64)
            if s.ndim != 1:
                raise ValueError("signs must be a 1D vector of length N.")
            if not np.all((s == -1.0) | (s == 1.0)):
                raise ValueError("All elements of signs must be either -1 or +1.")

    @property
    def cpp_model_type(self) -> _core.ModelType:
        return _MODEL_MAP[self.model_type]

    def resolve_signs(self, n_series: int) -> NDArray[np.float64]:
        if not self.asymmetric:
            return np.empty(0, dtype=np.float64)
        if self.signs is None:
            return np.full(n_series, -1.0, dtype=np.float64)
        s = np.asarray(self.signs, dtype=np.float64).ravel()
        if s.size != n_series:
            raise ValueError(f"Length of signs ({s.size}) does not match number of series ({n_series}).")
        return np.ascontiguousarray(s, dtype=np.float64)
