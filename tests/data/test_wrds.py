"""WRDS helpers that run without a connection: row conversion and the extract cache."""

from decimal import Decimal

import polars as pl
import pytest

from gnns.data import store, wrds
from tests.data.test_store import MANIFEST


class FakeCursor:
    def __init__(self, names, rows):
        self.description = [type("D", (), {"name": n})() for n in names]
        self._rows = rows

    def execute(self, sql, params=None):
        self.sql, self.params = sql, params

    def fetchall(self):
        return self._rows


def test_query_turns_numeric_columns_into_floats():
    cur = FakeCursor(["infocode", "ticker"], [(Decimal("72405"), "AAPL"), (Decimal("1.5"), "X")])
    df = wrds.query(cur, "SELECT 1", {"a": 1})
    assert df.schema == {"infocode": pl.Float64, "ticker": pl.String}
    assert df["infocode"].to_list() == [72405.0, 1.5]
    assert cur.params == {"a": 1}


def test_load_names_fetch_wrds_when_an_extract_is_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="gnns fetch-wrds"):
        wrds.load(tmp_path, "ds_tickers")
    store.write(pl.DataFrame({"a": [1]}), tmp_path / "wrds" / "x", MANIFEST, file="x.parquet")
    df, manifest = wrds.load(tmp_path, "x")
    assert df["a"].to_list() == [1] and manifest["file"] == "x.parquet"


def test_connect_without_a_username_says_where_to_set_it(monkeypatch):
    monkeypatch.setattr(wrds, "load_dotenv", lambda *a, **k: None)
    monkeypatch.delenv("WRDS_USERNAME", raising=False)
    with pytest.raises(RuntimeError, match="WRDS_USERNAME"):
        wrds.connect()


class FakeConn:
    """A connection whose cursor is a context manager that accepts any statement."""

    autocommit = False

    def cursor(self):
        return self

    def execute(self, sql, params=None):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _slow_login(monkeypatch, seconds: float, fail: bool = False):
    import time

    import psycopg2

    def connect(**kwargs):
        time.sleep(seconds)
        if fail:
            raise psycopg2.OperationalError("timeout expired")
        return FakeConn()

    monkeypatch.setattr(wrds, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setenv("WRDS_USERNAME", "someone")
    monkeypatch.setattr(wrds, "REMIND_S", 0.05)
    monkeypatch.setattr(wrds.psycopg2, "connect", connect)


def test_connect_says_it_is_waiting_for_duo_until_the_login_returns(monkeypatch, caplog):
    caplog.set_level("INFO", logger="gnns.data.wrds")
    _slow_login(monkeypatch, 0.18)
    wrds.connect()
    lines = [r.getMessage() for r in caplog.records]
    assert "WAITING FOR DUO" in lines[0]
    assert sum("STILL WAITING FOR DUO" in line for line in lines) >= 2
    assert "DUO APPROVED" in lines[-1]
    n = len(lines)
    import time

    time.sleep(0.15)  # the reminders stop once the login returns
    assert len(caplog.records) == n


def test_a_failed_login_stops_the_reminders_and_says_to_watch_the_phone(monkeypatch, caplog):
    caplog.set_level("INFO", logger="gnns.data.wrds")
    _slow_login(monkeypatch, 0.08, fail=True)
    with pytest.raises(RuntimeError, match="watching your phone"):
        wrds.connect()
    n = len(caplog.records)
    import time

    time.sleep(0.15)
    assert len(caplog.records) == n
    assert not any("DUO APPROVED" in r.getMessage() for r in caplog.records)
