"""Additional Tropical Storm Debby input fields from ERA5 (RDA ds633.0), in the format of FilesDebby/*.

Grid and domain as FilesDebby: 0.25 deg, lat 40 -> 0 (161, descending), lon -50 -> 40 (361).
Time: hourly, 2006-08-11 00:00 .. 2006-08-28 23:00 (432 steps).
Anomaly: per grid cell, standardized with the mean and standard deviation of the same hour of day over JUL-SEP 2006.

Fields (--field):
  vo500700 : relative vorticity, mean over 500, 550, 600, 650, 700 hPa (rebuilt vorticity input, variable vo)
  d200     : divergence at 200 hPa (variable d)
  cape     : CAPE, surface analysis (variable cape)
  msl      : mean sea level pressure (variable msl)

Usage:
  python make_debby_extra_inputs.py --field vo500700 --out vo500700_2006_rebuilt.nc [--nproc 8]
"""
import argparse
import multiprocessing as mp
from pathlib import Path

import pandas as pd
import xarray as xr

RDA = Path("/glade/campaign/collections/rda/data/d633000")
YEAR = 2006
WIN = ("08-11 00:00", "08-28 23:00")

SPEC = {
    "vo500700": dict(kind="pl", code="128_138_vo", var="VO", out="vo", levels=[500, 550, 600, 650, 700]),
    "d200": dict(kind="pl", code="128_155_d", var="D", out="d", levels=[200]),
    "cape": dict(kind="sfc", code="128_059_cape", var="CAPE", out="cape", levels=None),
    "msl": dict(kind="sfc", code="128_151_msl", var="MSL", out="msl", levels=None),
}


def _subset(da):
    da = da.sel(latitude=slice(40.0, 0.0))
    lon = ((da.longitude + 180.0) % 360.0) - 180.0
    da = da.assign_coords(longitude=lon).sortby("longitude").sel(longitude=slice(-50.0, 40.0))
    return da


def _read_pl_day(args):
    code, var, levels, day = args
    f = RDA / "e5.oper.an.pl" / day.strftime("%Y%m") / (
        f"e5.oper.an.pl.{code}.ll025sc.{day:%Y%m%d}00_{day:%Y%m%d}23.nc")
    with xr.open_dataset(f) as ds:
        da = _subset(ds[var].sel(level=levels)).mean("level").load()
    return da.astype("float64")


def _read_sfc_month(args):
    code, var, month = args
    end = (month + pd.offsets.MonthEnd(0))
    f = RDA / "e5.oper.an.sfc" / month.strftime("%Y%m") / (
        f"e5.oper.an.sfc.{code}.ll025sc.{month:%Y%m}0100_{end:%Y%m%d}23.nc")
    with xr.open_dataset(f) as ds:
        da = _subset(ds[var]).load()
    return da.astype("float64")


def load_jas(field, nproc=8):
    s = SPEC[field]
    with mp.get_context("fork").Pool(nproc) as pool:
        if s["kind"] == "pl":
            days = pd.date_range(f"{YEAR}-07-01", f"{YEAR}-09-30", freq="D")
            parts = pool.map(_read_pl_day, [(s["code"], s["var"], s["levels"], d) for d in days])
        else:
            months = pd.date_range(f"{YEAR}-07-01", f"{YEAR}-09-01", freq="MS")
            parts = pool.map(_read_sfc_month, [(s["code"], s["var"], m) for m in months])
    da = xr.concat(parts, "time")
    assert da.sizes["latitude"] == 161 and da.sizes["longitude"] == 361, da.sizes
    return da


def standardize(da):
    g = da.groupby("time.hour")
    return (g - g.mean("time")).groupby("time.hour") / da.groupby("time.hour").std("time")


def build(field, nproc=8):
    an = standardize(load_jas(field, nproc))
    an = an.sel(time=slice(pd.Timestamp(f"{YEAR}-{WIN[0]}"), pd.Timestamp(f"{YEAR}-{WIN[1]}")))
    an = an.drop_vars([c for c in an.coords if c not in ("time", "latitude", "longitude")])
    an = an.assign_coords(hour=("time", pd.to_datetime(an.time.values).hour.astype("int64")))
    out = an.astype("float32").rename(SPEC[field]["out"])
    out.attrs = dict(source="ERA5 ds633.0 " + SPEC[field]["code"], standardization=f"per grid cell, JAS {YEAR}, by hour")
    assert out.sizes["time"] == 432, out.sizes
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--field", required=True, choices=list(SPEC))
    ap.add_argument("--nproc", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = build(a.field, a.nproc)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_dataset().to_netcdf(a.out)
    print("wrote", a.out, dict(out.sizes))


if __name__ == "__main__":
    main()
