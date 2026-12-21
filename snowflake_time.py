"""Decode X/Twitter and Discord snowflake IDs to UTC timestamps, and the reverse.

A snowflake stores milliseconds since a platform-specific epoch above
22 bits of machine, process and sequence data.
"""

import argparse
import json
import re
import sys
from datetime import datetime, timedelta, timezone
from typing import NamedTuple, Optional, Tuple
from urllib.parse import urlsplit

__version__ = "1.1.0"

EPOCHS_MS = {
    "x": 1288834974657,        # 2010-11-04 01:42:54.657 UTC
    "discord": 1420070400000,  # 2015-01-01 00:00:00 UTC
}
ALIASES = {"x": "x", "twitter": "x", "discord": "discord"}

# Names of the low 22 bits (5 + 5 + 12) for each platform.
FIELD_NAMES = {
    "x": ("datacenter", "worker", "sequence"),
    "discord": ("worker", "process", "increment"),
}

MAX_ID = (1 << 63) - 1
MAX_IDS = {"x": MAX_ID, "discord": (1 << 64) - 1}
_MS = timedelta(milliseconds=1)

_X_URL = re.compile(
    r"/(?:i/web|[A-Za-z0-9_]{1,15})/status(?:es)?/([0-9]+)(?:/.*)?", re.I
)
_DISCORD_URL = re.compile(
    r"/channels/(?:[0-9]+|@me)/([0-9]+)(?:/([0-9]+))?/?", re.I
)


class Snowflake(NamedTuple):
    id: int
    platform: str
    unix_ms: int
    fields: dict

    @property
    def utc(self) -> datetime:
        return datetime(1970, 1, 1, tzinfo=timezone.utc) + self.unix_ms * _MS


def _platform(name: str) -> str:
    try:
        return ALIASES[name.lower()]
    except KeyError:
        raise ValueError(f"unknown platform: {name!r} (use x or discord)") from None


def decode(sid: int, platform: str = "x") -> Snowflake:
    platform = _platform(platform)
    if not 0 <= sid <= MAX_IDS[platform]:
        raise ValueError(f"{sid} is not a valid 64-bit snowflake")
    ms = (sid >> 22) + EPOCHS_MS[platform]
    hi, mid, low = FIELD_NAMES[platform]
    fields = {hi: (sid >> 17) & 0x1F, mid: (sid >> 12) & 0x1F, low: sid & 0xFFF}
    return Snowflake(sid, platform, ms, fields)


def encode(when: datetime, platform: str = "x", last: bool = False) -> int:
    """Smallest snowflake for that millisecond (or the largest, with last=True).

    Naive datetimes are taken as UTC.
    """
    platform = _platform(platform)
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc) + EPOCHS_MS[platform] * _MS
    offset = (when - epoch) // _MS
    if offset < 0:
        raise ValueError(f"{when.isoformat()} is before the {platform} epoch ({epoch.isoformat()})")
    sid = offset << 22
    if last:
        sid |= (1 << 22) - 1
    if sid > MAX_IDS[platform]:
        raise ValueError("date too far in the future for a 64-bit snowflake")
    return sid


def parse(text: str) -> Tuple[int, Optional[str]]:
    """Get (id, platform) from a bare ID or a post/message URL.

    The platform is None for a bare number, since it can't be guessed.
    """
    text = text.strip()
    if text.isdigit():
        return int(text), None
    url = urlsplit(text if "://" in text else "https://" + text)
    host = url.hostname or ""
    if url.scheme in ("http", "https") and not url.username and not url.password:
        if any(host == name or host.endswith("." + name) for name in ("x.com", "twitter.com")):
            m = _X_URL.fullmatch(url.path)
            if m:
                return int(m.group(1)), "x"
        if any(host == name or host.endswith("." + name) for name in ("discord.com", "discordapp.com")):
            m = _DISCORD_URL.fullmatch(url.path)
            if m:
                # Message links use the message ID; channel links use the channel ID.
                return int(m.group(2) or m.group(1)), "discord"
    raise ValueError(f"no snowflake found in {text!r}")


def warnings_for(sf: Snowflake, now: Optional[datetime] = None) -> list:
    now = now or datetime.now(timezone.utc)
    out = []
    if (sf.id >> 22) < 60_000:
        out.append("decodes to under a minute after the epoch; probably not a snowflake "
                   "(X IDs from before Nov 2010 were sequential)")
    if sf.utc > now + timedelta(days=1):
        out.append("timestamp is in the future; wrong platform?")
    return out


# CLI

def _zone(name):
    if name is None or name.upper() == "UTC":
        return timezone.utc
    try:
        from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
    except ImportError:  # pragma: no cover
        raise ValueError("--tz needs Python 3.9+ (zoneinfo)") from None
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        raise ValueError(f"unknown time zone {name!r} "
                         "(on Windows you may need: pip install tzdata)") from None


def _fmt(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M:%S.") + f"{dt.microsecond // 1000:03d} " + (dt.tzname() or "")


def _parse_when(value: str, tz) -> datetime:
    value = value.strip()
    if value.endswith(("Z", "z")):
        value = value[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        raise ValueError(f"can't read date {value!r}; use ISO format, "
                         "e.g. 2024-03-01 or 2024-03-01T18:30:00") from None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=tz)
    return dt


def build_parser():
    p = argparse.ArgumentParser(
        prog="snowflake-time",
        description="Snowflake ID <-> timestamp for X/Twitter and Discord. "
                    "Accepts bare IDs and post/message URLs.",
    )
    p.add_argument("items", nargs="*", metavar="ID_OR_URL")
    p.add_argument("-p", "--platform", default="x", choices=sorted(ALIASES),
                   help="for bare IDs (default: x). URLs set it themselves")
    p.add_argument("--tz", help="IANA time zone for output and for --from input (default: UTC)")
    p.add_argument("--from", dest="when", metavar="DATETIME",
                   help="reverse mode: print the smallest snowflake for that instant")
    p.add_argument("--last", action="store_true",
                   help="with --from, print the largest snowflake in that millisecond instead")
    p.add_argument("--json", action="store_true", help="JSON output")
    p.add_argument("-v", "--verbose", action="store_true", help="also show the low 22 bits")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if (args.last and args.when is None) or (args.when is not None and args.items):
        print("snowflake-time: --last requires --from; --from cannot be combined with IDs or URLs", file=sys.stderr)
        return 2
    try:
        tz = _zone(args.tz)
    except ValueError as e:
        print(f"snowflake-time: {e}", file=sys.stderr)
        return 2

    if args.when is not None:
        try:
            dt = _parse_when(args.when, tz)
            sid = encode(dt, args.platform, last=args.last)
        except ValueError as e:
            print(f"snowflake-time: {e}", file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps({"platform": _platform(args.platform), "datetime": dt.isoformat(), "id": sid}))
        else:
            print(sid)
        return 0

    if not args.items:
        build_parser().print_usage(sys.stderr)
        return 2

    rc = 0
    rows = []
    for item in args.items:
        try:
            sid, plat = parse(item)
            sf = decode(sid, plat or args.platform)
        except ValueError as e:
            print(f"snowflake-time: {e}", file=sys.stderr)
            rc = 1
            continue
        for w in warnings_for(sf):
            print(f"warning: {sid}: {w}", file=sys.stderr)
        local = sf.utc.astimezone(tz)
        if args.json:
            row = {"id": sid, "platform": sf.platform, "unix_ms": sf.unix_ms,
                   "utc": sf.utc.isoformat(timespec="milliseconds"),
                   "local": local.isoformat(timespec="milliseconds")}
            if args.verbose:
                row.update(sf.fields)
            rows.append(row)
            continue
        line = f"{sid}  {_fmt(local)}"
        if args.verbose:
            extra = " ".join(f"{k}={v}" for k, v in sf.fields.items())
            line += f"  [{sf.platform}] unix_ms={sf.unix_ms} {extra}"
        print(line)

    if args.json:
        print(json.dumps(rows if len(rows) != 1 else rows[0], indent=2))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
