"""Open Power System Data hourly national load -> Monash TSF (read by the unchanged simulation loader).

Clock: fixed UTC+1 (no daylight-saving jumps), stamps mark the START of the hour as in the source.
Missing hours are filled ONLY with past values: same hour one week earlier, else one day earlier,
else the last observed value. Reads the downloaded file, so run with:  python -I opsd_convert.py ...
"""
import site
import sys

site.addsitedir(site.getusersitepackages())
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FIRST, LAST = "2015-01-02 00:00", "2019-12-31 23:00"  # UTC; day 1 has leading gaps; stops before the pandemic
COLUMN = "{}_load_actual_entsoe_transparency"


def read_source(path, countries):
    columns = [COLUMN.format(c) for c in countries]
    frame = pd.read_csv(path, usecols=["utc_timestamp", *columns], parse_dates=["utc_timestamp"])
    frame = frame.set_index(frame["utc_timestamp"].dt.tz_localize(None)).drop(columns="utc_timestamp")
    frame.columns = list(frame.columns.str.slice(0, 2))
    return frame.loc[FIRST:LAST, countries].asfreq("h")


def fill_from_past(series):
    values = series.to_numpy(float).copy()
    for i in np.where(~np.isfinite(values))[0]:  # in time order, so earlier fills can be reused
        for lag in (168, 24):
            if i >= lag and np.isfinite(values[i - lag]):
                values[i] = values[i - lag]
                break
        else:
            assert i > 0, "series starts with a gap"
            values[i] = values[i - 1]
    return values


def write_tsf(frame, path):
    start = (frame.index[0] + pd.Timedelta(hours=1)).strftime("%Y-%m-%d %H-%M-%S")
    lines = ["# Open Power System Data time series 2020-10-06, hourly national load, clock UTC+1",
             "@relation opsd_load", "@attribute series_name string", "@attribute start_timestamp date",
             "@frequency hourly", "@data"]
    for country in frame.columns:
        lines.append(f"{country}:{start}:" + ",".join(f"{v:.2f}" for v in fill_from_past(frame[country])))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    from pathlib import Path
    source, target, countries = sys.argv[1], Path(sys.argv[2]), sys.argv[3].split(",")
    target.parent.mkdir(parents=True, exist_ok=True)
    write_tsf(read_source(source, countries), target)
    print("written", target.name, countries)
