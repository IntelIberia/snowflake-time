import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta, timezone

import snowflake_time as st

UTC = timezone.utc


class DecodeTests(unittest.TestCase):
    def test_x_known_id(self):
        # 1586738276130144257 >> 22 = 378307885201 ms after the X epoch
        # 378307885201 + 1288834974657 = 1667142859858 ms
        # = 2022-10-30 15:14:19.858 UTC
        sf = st.decode(1586738276130144257, "x")
        self.assertEqual(1586738276130144257 >> 22, 378307885201)
        self.assertEqual(sf.unix_ms, 1667142859858)
        self.assertEqual(sf.utc, datetime(2022, 10, 30, 15, 14, 19, 858000, tzinfo=UTC))
        self.assertEqual(sf.fields, {"datacenter": 0, "worker": 12, "sequence": 1})

    def test_discord_docs_example(self):
        # example ID from Discord's API reference
        sf = st.decode(175928847299117063, "discord")
        self.assertEqual(sf.unix_ms, 1462015105796)
        self.assertEqual(sf.utc, datetime(2016, 4, 30, 11, 18, 25, 796000, tzinfo=UTC))
        self.assertEqual(sf.fields, {"worker": 1, "process": 0, "increment": 7})

    def test_epochs(self):
        self.assertEqual(st.decode(1 << 22, "discord").utc,
                         datetime(2015, 1, 1, 0, 0, 0, 1000, tzinfo=UTC))
        self.assertEqual(st.decode(1 << 22, "twitter").utc,
                         datetime(2010, 11, 4, 1, 42, 54, 658000, tzinfo=UTC))

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            st.decode(-1)
        with self.assertRaises(ValueError):
            st.decode(1 << 63)
        with self.assertRaises(ValueError):
            st.decode(123, "mastodon")

    def test_discord_unsigned_range(self):
        for sid in (1 << 63, (1 << 64) - 1):
            sf = st.decode(sid, "discord")
            self.assertEqual(sf.unix_ms, (sid >> 22) + st.EPOCHS_MS["discord"])
            self.assertEqual(st.encode(sf.utc, "discord", last=True), sid | ((1 << 22) - 1))
        with self.assertRaises(ValueError):
            st.decode(1 << 64, "discord")


class EncodeTests(unittest.TestCase):
    def test_epoch_roundtrip(self):
        for platform, epoch_ms in st.EPOCHS_MS.items():
            epoch = datetime(1970, 1, 1, tzinfo=UTC) + timedelta(milliseconds=epoch_ms)
            self.assertEqual(st.encode(epoch, platform), 0)
            self.assertEqual(st.decode(0, platform).utc, epoch)

    def test_roundtrip(self):
        when = datetime(2024, 2, 29, 23, 0, tzinfo=UTC)
        for plat in ("x", "discord"):
            sid = st.encode(when, plat)
            self.assertEqual(sid & ((1 << 22) - 1), 0)
            self.assertEqual(st.decode(sid, plat).utc, when)
            self.assertEqual(st.decode(sid - 1, plat).utc, when - timedelta(milliseconds=1))

    def test_last(self):
        when = datetime(2024, 2, 29, 23, 0, tzinfo=UTC)
        first = st.encode(when)
        last = st.encode(when, last=True)
        self.assertEqual(last - first, (1 << 22) - 1)
        self.assertEqual(st.decode(last + 1).utc, when + timedelta(milliseconds=1))

    def test_known_value(self):
        self.assertEqual(st.encode(datetime(2022, 10, 30, 15, 14, 19, 858000, tzinfo=UTC)),
                         378307885201 << 22)

    def test_naive_is_utc(self):
        self.assertEqual(st.encode(datetime(2023, 1, 1)),
                         st.encode(datetime(2023, 1, 1, tzinfo=UTC)))

    def test_before_epoch(self):
        with self.assertRaises(ValueError):
            st.encode(datetime(2014, 12, 31, tzinfo=UTC), "discord")


class ParseTests(unittest.TestCase):
    def test_x_urls(self):
        for url in (
            "https://x.com/someuser/status/1586738276130144257",
            "https://twitter.com/someuser/status/1586738276130144257?s=20",
            "mobile.twitter.com/i/web/status/1586738276130144257",
            "x.com/a_b/statuses/1586738276130144257/photo/1",
        ):
            self.assertEqual(st.parse(url), (1586738276130144257, "x"), url)

    def test_discord_urls(self):
        msg = "https://discord.com/channels/81384788765712384/81384788765712385/175928847299117063"
        self.assertEqual(st.parse(msg), (175928847299117063, "discord"))
        chan = "https://ptb.discordapp.com/channels/@me/81384788765712385"
        self.assertEqual(st.parse(chan), (81384788765712385, "discord"))

    def test_bare_and_garbage(self):
        self.assertEqual(st.parse(" 175928847299117063 "), (175928847299117063, None))
        with self.assertRaises(ValueError):
            st.parse("https://example.com/status/123")

    def test_url_host_and_complete_id(self):
        for value in ("https://example.com/x.com/user/status/123",
                      "https://x.com/user/status/123abc",
                      "https://discord.com/channels/1/2/3abc",
                      "https://example.com/discord.com/channels/1/2/3",
                      "https://x.com@evil.com/user/status/123",
                      "ftp://x.com/user/status/123"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                st.parse(value)


class CliTests(unittest.TestCase):
    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = st.main(list(argv))
        return rc, out.getvalue(), err.getvalue()

    def test_decode_tz(self):
        rc, out, _ = self.run_cli("--tz", "Europe/Madrid", "1586738276130144257")
        self.assertEqual(rc, 0)
        self.assertEqual(out.strip(), "1586738276130144257  2022-10-30 16:14:19.858 CET")

    def test_reverse_uses_tz(self):
        rc, out, _ = self.run_cli("--from", "2024-03-01", "--tz", "Europe/Madrid")
        self.assertEqual(rc, 0)
        sid = int(out)
        self.assertEqual(st.decode(sid).utc, datetime(2024, 2, 29, 23, 0, tzinfo=UTC))

    def test_json(self):
        rc, out, _ = self.run_cli("--json", "-p", "discord", "175928847299117063")
        self.assertEqual(json.loads(out)["utc"], "2016-04-30T11:18:25.796+00:00")

    def test_warning_and_error(self):
        rc, out, err = self.run_cli("20", "not-an-id")
        self.assertEqual(rc, 1)
        self.assertIn("probably not a snowflake", err)
        self.assertIn("no snowflake found", err)

    def test_invalid_date_and_zone_return_usage_error(self):
        for argv in (("--from", "bad"), ("--from", ""),
                     ("--tz", "No/Such_Zone", "175928847299117063")):
            with self.subTest(argv=argv):
                rc, out, err = self.run_cli(*argv)
                self.assertEqual(rc, 2)
                self.assertEqual(out, "")
                self.assertTrue(err.startswith("snowflake-time:"))

    def test_conflicting_modes(self):
        for argv in (("--last", "175928847299117063"),
                     ("--from", "2024-01-01", "175928847299117063")):
            with self.subTest(argv=argv):
                rc, out, err = self.run_cli(*argv)
                self.assertEqual(rc, 2)
                self.assertEqual(out, "")
                self.assertIn("--from", err)


if __name__ == "__main__":
    unittest.main()
