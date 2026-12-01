"""Already aggregated block maxima; no hidden filtering or reaggregation."""
import csv
from pathlib import Path
import numpy as np
from .config import _Immutable


class ObservationData(_Immutable):
    """Packed block maxima with fixed station coordinates and optional IDs.

    Parameters
    ----------
    values : (L,) np.ndarray
        L finite observed block maxima, including zeros and negative values.
    station_index : (L,) np.ndarray
        Integer station indices for each maximum, in 0, ..., N-1.
    station_xy : (N, 2) np.ndarray
        Cartesian coordinates for the N stations.
    station_ids : sequence of str, optional
        One distinct identifier per station.
    """

    def __init__(self, values, station_index, station_xy, station_ids=None):
        self.values = values
        self.station_index = station_index
        self.station_xy = station_xy
        self.station_ids = station_ids

        y = np.array(self.values, dtype=float, copy=True)
        i0 = np.asarray(self.station_index)
        xy = np.array(self.station_xy, dtype=float, copy=True)
        if y.ndim != 1 or not len(y) or not np.isfinite(y).all():
            raise ValueError(
                "Packed values must be nonempty, one-dimensional and finite")
        if i0.shape != y.shape or not np.issubdtype(i0.dtype, np.integer):
            raise ValueError(
                "station_index must be an integer vector matching values")
        i = np.array(i0, dtype=np.int64, copy=True)
        if xy.ndim != 2 or xy.shape[1] != 2 or not len(xy) or not np.isfinite(
                xy).all():
            raise ValueError("station_xy must be finite with shape (N,2)")
        if i.min() < 0 or i.max() >= len(xy):
            raise ValueError("Observation station_index is out of bounds")
        if np.any(np.bincount(i, minlength=len(xy)) == 0):
            raise ValueError(
                "Each supplied station must have an observed block maximum")
        ids = self.station_ids
        if ids is not None and (len(ids) != len(xy)
                                or len(set(ids)) != len(ids)):
            raise ValueError(
                "station_ids must contain one distinct ID per station")
        for name, value in (("values", y), ("station_index", i),
                            ("station_xy", xy)):
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        if ids is not None:
            object.__setattr__(self, "station_ids", tuple(str(x) for x in ids))

        self._sealed = True

    @classmethod
    def from_matrix(cls, observations, station_xy):
        y = np.asarray(observations, dtype=float)
        if y.ndim != 2 or y.shape[0] != len(station_xy) or np.isinf(y).any():
            raise ValueError(
                "observations need shape (stations, blocks); NaN is allowed"
            )
        observed = np.isfinite(y)
        index = np.broadcast_to(np.arange(y.shape[0])[:, None], y.shape)
        return cls(y[observed], index[observed], station_xy)

    @classmethod
    def load(cls, path):
        """NPZ: matrix form or packed values/station_index/station_xy form."""
        with np.load(Path(path), allow_pickle=False) as d:
            if "observations" in d:
                return cls.from_matrix(d["observations"], d["station_xy"])
            ids = tuple(
                d["station_ids"].astype(str)) if "station_ids" in d else None
            return cls(d["values"], d["station_index"], d["station_xy"], ids)

    @classmethod
    def from_csv(cls, path, *, value_column="value",
                 station_column="station_id", x_column="x", y_column="y",
                 year_column="year"):
        """Read a long CSV of FINAL block maxima; retain zeros and reject NaNs.

        Columns: station_id,x,y,value and optional year. Duplicate station-year
        rows are rejected when the year column exists. No completeness or
        snowfall-specific quality-control policy is imposed by this loader.
        """
        with open(path, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            raise ValueError("Empty block-maxima CSV")
        required = {value_column, station_column, x_column, y_column}
        if not required.issubset(rows[0]):
            raise ValueError(f"CSV must include {sorted(required)}")
        ids, lookup, xy, indices, values, seen = [], {}, [], [], [], set()
        for row_number, row in enumerate(rows, 2):
            sid = row[station_column].strip()
            if not sid:
                raise ValueError(f"Empty station ID at CSV row {row_number}")
            coord = (float(row[x_column]), float(row[y_column]))
            if sid not in lookup:
                lookup[sid] = len(ids)
                ids.append(sid)
                xy.append(coord)
            elif not np.allclose(coord, xy[lookup[sid]], rtol=0, atol=1e-8):
                raise ValueError(f"Station {sid} has inconsistent coordinates")
            if year_column in row:
                tag = (sid, row[year_column])
                if tag in seen:
                    raise ValueError(f"Duplicate station/block row: {tag}")
                seen.add(tag)
            indices.append(lookup[sid])
            values.append(float(row[value_column]))
        return cls(values, np.asarray(indices, dtype=np.int64), xy, tuple(ids))

    @property
    def counts(self):
        return np.bincount(self.station_index, minlength=len(self.station_xy))

    def audit(self):
        low = np.full(len(self.station_xy), np.inf)
        high = np.full(len(self.station_xy), -np.inf)
        np.minimum.at(low, self.station_index, self.values)
        np.maximum.at(high, self.station_index, self.values)
        return {
            "stations": len(self.station_xy), "observed_maxima": len(
                self.values), "zero_maxima_retained": int(
                    np.sum(self.values == 0)), "negative_maxima_retained": int(
                        np.sum(self.values < 0)),
            "all_zero_stations_retained": int(
                np.sum((low == 0) & (high == 0))),
            "constant_stations_with_multiple_blocks": int(
                np.sum((low == high) & (self.counts > 1))),
            "min_blocks_per_station": int(self.counts.min()),
            "max_blocks_per_station": int(self.counts.max()),
            "response_min": float(self.values.min()), "response_max": float(
                self.values.max()), "automatic_quality_filtering": False
        }
