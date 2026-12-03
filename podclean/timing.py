"""Timestamp formatting helpers."""

from __future__ import annotations


def fmt_clock(seconds: float, *, tenths: bool = True) -> str:
    """Format *seconds* as ``MM:SS`` or ``MM:SS.t`` (or ``H:MM:SS``)."""
    if seconds < 0:
        return "-" + fmt_clock(-seconds, tenths=tenths)
    total = round(float(seconds), 1) if tenths else float(seconds)
    hours, rem = divmod(total, 3600)
    minutes, sec = divmod(rem, 60)
    if tenths:
        body = f"{int(minutes):02d}:{sec:04.1f}"
    else:
        body = f"{int(minutes):02d}:{int(sec):02d}"
    if hours >= 1:
        return f"{int(hours)}:{body}"
    return body


def fmt_duration(seconds: float) -> str:
    """Format *seconds* as ``Xm YYs`` or ``Xh YYm ZZs``.

    Negative values keep their sign so inverted regions cannot look like a
    long positive span (``-813`` used to render as ``46m 27s``).
    """
    sign = "-" if seconds < 0 else ""
    m, s = divmod(abs(int(seconds)), 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{sign}{h}h {m:02d}m {s:02d}s"
    return f"{sign}{m}m {s:02d}s"
