"""Additional PNW21 input field (2 m temperature) built like the other PNW anomaly files
(`JointFiles/<stem>_daily{,_anoms}.nc`).

Recipe:
  1. daily means: ERA5 ds633.0 `e5.oper.an.sfc` monthly hourly files, nearest-neighbour selection of lat -30..90 and
     lon 0..359 at 1 deg, `resample(time="1D").mean()`, 1995-01-01..2024-12-31.
  2. anomalies: drop Feb 29; climatological mean per day of year = mean over years of the 29-day centred running mean
     (min_periods 1) of the daily series; anomaly = daily - climatological mean; linear trend over years removed per
     (cell, day of year); standard deviation over years (ddof 0) per day of year, smoothed with a circular 29-day
     running mean; standardized anomaly = detrended anomaly / smoothed standard deviation.

python make_pnw_extra_anoms.py --out DIR [--nproc 32]
Outputs: DIR/t2m_daily.nc, DIR/t2m_daily_anoms.nc (variable VAR_2T)
"""
from __future__ import annotations

import argparse
import calendar
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ERA5 = "/glade/campaign/collections/gdex/data/d633000/"
CODE, NAME = "128_167_2t.ll025sc", "VAR_2T"
LAT = np.arange(-30, 91, 1)
LON = np.arange(0, 360, 1)


def month_path(y, m):
    last = calendar.monthrange(y, m)[1]
    ym = f"{y}{m:02d}"
    return f"{ERA5}e5.oper.an.sfc/{ym}/e5.oper.an.sfc.{CODE}.{ym}0100_{ym}{last:02d}23.nc"


def daily_month(args):
    y, m = args
    with xr.open_dataset(month_path(y, m)) as ds:
        d = ds.sel(latitude=LAT, longitude=LON, method="nearest").load()
        return d[[NAME]].resample(time="1D").mean()


def build_daily(nproc, years=(1995, 2024)):
    months = [(y, m) for y in range(years[0], years[1] + 1) for m in range(1, 13)]
    with get_context("fork").Pool(nproc) as pool:
        parts = pool.map(daily_month, months, chunksize=1)
    return xr.concat(parts, dim="time").sortby("time")


def anoms(daily: xr.Dataset) -> xr.DataArray:
    name = list(daily.data_vars)[0]
    t = pd.to_datetime(daily.time.values)
    data = daily[name].isel(time=~((t.day == 29) & (t.month == 2)))
    tt = pd.to_datetime(data.time.values)
    ny = len(tt.year.unique())
    if data.sizes["time"] != 365 * ny:
        raise ValueError("expected whole years")
    x = data.transpose("time", "latitude", "longitude").values.astype(np.float64)
    # 29-day centred running mean over the continuous series, min_periods 1 (xarray rolling semantics)
    sm = data.astype(np.float64).rolling(time=29, center=True, min_periods=1).mean() \
        .transpose("time", "latitude", "longitude").values
    nl, no = x.shape[1], x.shape[2]
    xr_ = x.reshape(ny, 365, nl, no)
    clim = sm.reshape(ny, 365, nl, no).mean(axis=0)
    a = xr_ - clim[None]
    yrs = np.asarray(sorted(tt.year.unique()), dtype=np.float64)
    yc = yrs - yrs.mean()
    slope = np.tensordot(yc, a, axes=(0, 0)) / float((yc * yc).sum())
    icpt = a.mean(axis=0)
    trend = icpt[None] + slope[None] * yc[:, None, None, None]
    ad = a - trend
    sd = ad.std(axis=0)                                   # ddof 0, as xarray .std
    h = 14
    wrap = np.concatenate([sd[-h:], sd, sd[:h]], axis=0)
    cs = np.cumsum(np.concatenate([np.zeros((1, nl, no)), wrap], axis=0), axis=0)
    sds = (cs[29:] - cs[:-29]) / 29.0                     # centred 29-day mean, length 365
    z = (ad / sds[None]).reshape(ny * 365, nl, no)
    out = xr.DataArray(z.astype(np.float32), dims=("time", "latitude", "longitude"),
                       coords=dict(time=data.time.values, latitude=data.latitude.values,
                                   longitude=data.longitude.values), name=name)
    return out.transpose("latitude", "longitude", "time")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--nproc", type=int, default=32)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    daily = build_daily(a.nproc)
    daily.to_netcdf(out / "t2m_daily.nc")
    an = anoms(daily)
    an.to_netcdf(out / "t2m_daily_anoms.nc")
    print("wrote", out, dict(an.sizes), flush=True)


if __name__ == "__main__":
    main()
