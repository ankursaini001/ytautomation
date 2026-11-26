"""Professional Dashboard earnings CSV import."""

from __future__ import annotations

from datetime import date

import pytest

from ytagent.db.models import AuditLog, ChannelDailyMetric, DailyMetric, Platform
from ytagent.platforms.facebook.dashboard_import import import_earnings_csv


def _write(tmp_path, name: str, text: str, bom: bool = True):
    p = tmp_path / name
    p.write_bytes((b"\xef\xbb\xbf" if bom else b"") + text.encode("utf-8"))
    return p


def test_import_with_bom_matches_videos_and_aggregates_rest(session, channel, make_video, tmp_path):
    v1 = make_video(facebook_video_id="111")
    v2 = make_video(facebook_video_id="222", title="Second")
    # existing metric row for v1 must keep its views
    session.add(DailyMetric(video_id=v1.id, platform=Platform.FACEBOOK, day=date(2026, 11, 1), views=900))
    session.flush()
    csv_path = _write(tmp_path, "earnings.csv", (
        "Date,Video ID,Title,Approximate earnings (USD)\n"
        "2026-11-01,111,How AI agents work,$1.50\n"
        "2026-11-01,111,How AI agents work,0.25\n"
        "2026-11-01,222,Second,\"$1,002.10\"\n"
        "2026-11-01,999,Someone else's,0.40\n"
        "2026-11-02,,Page bonus,3.00\n"
        "Total,,,1007.25\n"
    ))
    res = import_earnings_csv(session, channel, csv_path, "human:owner")

    assert (res.rows, res.matched_videos, res.channel_rows, res.skipped) == (6, 2, 2, 1)
    m1 = session.query(DailyMetric).filter_by(video_id=v1.id, day=date(2026, 11, 1)).one()
    assert m1.estimated_revenue == pytest.approx(1.75) and m1.views == 900
    m2 = session.query(DailyMetric).filter_by(video_id=v2.id).one()
    assert m2.estimated_revenue == pytest.approx(1002.10) and m2.platform == Platform.FACEBOOK
    ch = {c.day: c.estimated_revenue for c in session.query(ChannelDailyMetric).filter_by(channel_id=channel.id)}
    # The channel row is the Page's daily TOTAL (attributed 1.75 + 1002.10 + unattributed 0.40), as for YouTube.
    assert ch == {date(2026, 11, 1): pytest.approx(1004.25), date(2026, 11, 2): pytest.approx(3.00)}
    assert any("999" in w for w in res.warnings)
    assert any("Total" in w for w in res.warnings)

    log = session.query(AuditLog).filter_by(action="facebook.earnings_imported").one()
    assert log.actor == "human:owner" and log.entity_id == str(channel.id)
    assert log.details["rows"] == 6 and log.details["file"] == "earnings.csv" and len(log.details["sha256"]) == 64

    # Re-import is idempotent (values set, not added)
    import_earnings_csv(session, channel, csv_path, "human:owner")
    m1 = session.query(DailyMetric).filter_by(video_id=v1.id, day=date(2026, 11, 1)).one()
    assert m1.estimated_revenue == pytest.approx(1.75)
    assert session.query(ChannelDailyMetric).count() == 2


def test_varied_headers_semicolon_post_ids_and_currency(session, channel, make_video, tmp_path):
    v = make_video(facebook_video_id="555")
    csv_path = _write(tmp_path, "export.csv", (
        "DAY;Post ID;Post title;Estimated Earnings;CURRENCY\n"
        "11/03/2026;PAGE1_555;Reel;2.5;usd\n"
        "11/03/2026;PAGE1_555;Reel;9.9;EUR\n"
        "11/04/2026;PAGE1_555;Reel;1,10 €;\n"
        "11/04/2026;PAGE1_555;Reel;0.5;\n"
    ))
    res = import_earnings_csv(session, channel, csv_path, "agent:analytics")
    assert res.rows == 4 and res.skipped == 2 and res.matched_videos == 1 and res.channel_rows == 2
    got = {m.day: m.estimated_revenue for m in session.query(DailyMetric).filter_by(video_id=v.id)}
    assert got == {date(2026, 11, 3): pytest.approx(2.5), date(2026, 11, 4): pytest.approx(0.5)}
    totals = {c.day: c.estimated_revenue for c in session.query(ChannelDailyMetric)}
    assert totals == {date(2026, 11, 3): pytest.approx(2.5), date(2026, 11, 4): pytest.approx(0.5)}
    assert any("EUR" in w and "no FX" in w for w in res.warnings)


def test_page_level_export_without_video_column(session, channel, tmp_path):
    csv_path = _write(tmp_path, "page.csv", "Date\tEarnings\n2026-11-05\t4.20\n2026-11-06\t1.00\n", bom=False)
    res = import_earnings_csv(session, channel, csv_path, "human:owner")
    assert res.channel_rows == 2 and res.matched_videos == 0
    rows = session.query(ChannelDailyMetric).order_by(ChannelDailyMetric.day).all()
    assert [r.estimated_revenue for r in rows] == [pytest.approx(4.2), pytest.approx(1.0)]
    assert all(r.platform == Platform.FACEBOOK for r in rows)


def test_header_currency_non_usd_skips_all(session, channel, tmp_path):
    csv_path = _write(tmp_path, "inr.csv", "Date,Approximate earnings (INR)\n2026-11-05,420\n")
    res = import_earnings_csv(session, channel, csv_path, "human:owner")
    assert res.skipped == 1 and res.channel_rows == 0
    assert session.query(ChannelDailyMetric).count() == 0


def test_video_on_other_channel_not_matched(session, channel, make_video, tmp_path):
    from ytagent.db.models import Channel

    other = Channel(key="space", name="Space", niche="space")
    session.add(other)
    session.flush()
    make_video(channel=other, facebook_video_id="777")
    csv_path = _write(tmp_path, "e.csv", "Date,Video ID,Earnings\n2026-11-05,777,1.00\n")
    res = import_earnings_csv(session, channel, csv_path, "human:owner")
    assert res.matched_videos == 0 and res.channel_rows == 1


def test_missing_required_columns(session, channel, tmp_path):
    csv_path = _write(tmp_path, "bad.csv", "Date,Video ID,Views\n2026-11-05,1,10\n")
    with pytest.raises(ValueError, match="earnings"):
        import_earnings_csv(session, channel, csv_path, "human:owner")


def test_dayfirst_option(session, channel, tmp_path):
    csv_path = _write(tmp_path, "uk.csv", "Date,Earnings\n03/11/2026,1.00\n")
    import_earnings_csv(session, channel, csv_path, "human:owner", dayfirst=True)
    assert session.query(ChannelDailyMetric).one().day == date(2026, 11, 3)


def test_import_then_monthly_net_revenue_counts_attributed_and_page_level(session, channel, make_video, tmp_path):
    """Regression: per-video earnings were dropped when the same day also had page-level earnings."""
    from ytagent.analytics.reports import monthly_net_revenue

    channel.facebook_page_id = "PAGE1"
    make_video(facebook_video_id="111")
    csv_path = _write(tmp_path, "e.csv", (
        "Date,Video ID,Earnings\n"
        "2026-11-01,111,100.00\n"
        "2026-11-01,,0.40\n"
        "2026-11-02,111,5.00\n"
    ))
    import_earnings_csv(session, channel, csv_path, "human:owner")
    rev = monthly_net_revenue(session, 2026, 11, channel, today=date(2026, 12, 20))
    assert rev.revenue == pytest.approx(105.40)
    assert rev.by_platform == {"facebook": pytest.approx(105.40)}
