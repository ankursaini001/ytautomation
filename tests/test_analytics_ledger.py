"""Cost ledger and policy event log."""

from __future__ import annotations

import math
from datetime import UTC, date, datetime

import pytest
from sqlalchemy import select

from ytagent.analytics.ledger import list_policy_events, record_cost, record_policy_event
from ytagent.db.models import AuditLog, Channel, CostCategory, CostEntry


def test_record_cost_channel_and_shared(session, channel):
    a = record_cost(session, date(2026, 10, 3), CostCategory.LLM, 4.25, "scripts", channel=channel, ref="req_1")
    b = record_cost(session, date(2026, 10, 3), "server", 20, "VPS")
    assert a.channel_id == channel.id and a.category is CostCategory.LLM and a.amount_usd == 4.25
    assert b.channel_id is None and b.category is CostCategory.SERVER
    audits = session.scalars(select(AuditLog).where(AuditLog.action == "cost.recorded")).all()
    assert len(audits) == 2 and audits[0].details["amount_usd"] == 4.25


def test_record_cost_ref_is_idempotent(session, channel):
    a = record_cost(session, date(2026, 10, 3), CostCategory.LLM, 1.0, "x", channel=channel, ref="req_1")
    b = record_cost(session, date(2026, 10, 3), CostCategory.LLM, 1.0, "x", channel=channel, ref="req_1")
    assert a.id == b.id
    assert len(session.scalars(select(CostEntry)).all()) == 1


@pytest.mark.parametrize("amount", [-1, math.nan, math.inf])
def test_record_cost_rejects_bad_amounts(session, amount):
    with pytest.raises(ValueError):
        record_cost(session, date(2026, 10, 3), CostCategory.GPU, amount, "x")


def test_record_cost_rejects_unknown_category(session):
    with pytest.raises(ValueError, match="unknown cost category"):
        record_cost(session, date(2026, 10, 3), "snacks", 1.0, "x")


def test_policy_events_round_trip_and_filter(session, channel, make_video):
    v = make_video()
    record_policy_event(session, channel, "claim", {"claimant": "Label X", "action": "monetize"}, "human:owner",
                        occurred_at=datetime(2026, 10, 2, 9, 0, tzinfo=UTC), video=v, platform="youtube")
    record_policy_event(session, channel, "strike", {"policy": "copyright"}, "human:owner",
                        occurred_at=date(2026, 10, 10))
    record_policy_event(session, channel, "monetisation_change", {"status": "limited ads"}, "agent:analytics",
                        occurred_at=date(2026, 11, 1))

    entry = session.scalars(select(AuditLog).where(AuditLog.action == "policy.claim")).one()
    assert entry.entity == "channel" and entry.entity_id == str(channel.id)

    all_events = list_policy_events(session, channel)
    assert [e.kind for e in all_events] == ["claim", "strike", "monetisation_change"]
    claim = all_events[0]
    assert claim.video_id == v.id and claim.platform == "youtube"
    assert claim.details == {"claimant": "Label X", "action": "monetize"}
    assert claim.occurred_at == datetime(2026, 10, 2, 9, 0)

    october = list_policy_events(session, channel, date(2026, 10, 1), date(2026, 10, 31))
    assert [e.kind for e in october] == ["claim", "strike"]
    # end date is inclusive of the whole day
    assert len(list_policy_events(session, channel, date(2026, 10, 10), date(2026, 10, 10))) == 1
    assert [e.kind for e in list_policy_events(session, channel, kinds={"strike"})] == ["strike"]


def test_policy_events_are_per_channel(session, channel):
    other = Channel(key="space", name="Space", niche="space")
    session.add(other)
    session.flush()
    record_policy_event(session, other, "strike", {}, "human:owner")
    assert list_policy_events(session, channel) == []
    assert len(list_policy_events(session, other)) == 1


def test_policy_event_validation(session, channel, make_video):
    with pytest.raises(ValueError, match="unknown policy event kind"):
        record_policy_event(session, channel, "shadowban", {}, "human:owner")
    with pytest.raises(ValueError):
        record_policy_event(session, channel, "claim", {}, "human:owner", platform="tiktok")
    other = Channel(key="space", name="Space", niche="space")
    session.add(other)
    session.flush()
    v = make_video(channel=other)
    with pytest.raises(ValueError, match="belongs to channel"):
        record_policy_event(session, channel, "claim", {}, "human:owner", video=v)
    with pytest.raises(ValueError):
        list_policy_events(session, channel, kinds={"nope"})
