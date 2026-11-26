"""Monthly policy watch: HTML normalisation, hashing, change detection, snapshots, per-page failure isolation."""

from __future__ import annotations

from datetime import datetime, timedelta

import httpx
import pytest
import respx
from sqlalchemy import select

from ytagent.db.models import AuditLog, PolicySnapshot
from ytagent.policy_watch import (
    POLICY_PAGES,
    PolicyPage,
    changed_since,
    check_policies,
    content_hash,
    html_to_text,
    latest_snapshot,
    load_policy_pages,
    render_policy_report,
    write_policy_report,
)

A = PolicyPage("yt_reused", "YouTube reused content", "https://policy.example/reused", "youtube")
B = PolicyPage("meta_unoriginal", "Meta unoriginal content", "https://policy.example/meta", "meta")
T0 = datetime(2026, 10, 1, 9, 0)


def page(paragraphs: list[str], extra: str = "") -> str:
    body = "".join(f"<p>{p}</p>" for p in paragraphs)
    return (f"<html><head><title>Policy</title><script>var t={extra!r};</script><style>p{{}}</style></head>"
            f"<body><nav>Menu {extra}</nav><main><h1>Policy</h1>{body}</main><footer>(c) {extra}</footer>"
            "</body></html>")


RULES = ["Channels built mainly on other creators' videos are not monetisable. " * 3,
         "Adding original commentary changes the assessment. " * 3,
         "Mass-produced, templated content is inauthentic. " * 3]


def nosleep(_s: float) -> None:
    return None


def run_check(session, tmp_path, pages=(A, B), now=T0, **kw):
    return check_policies(session, list(pages), snapshot_dir=tmp_path / "snaps", now=now, sleep=nosleep,
                          client=httpx.Client(), **kw)


# ---------------------------------------------------------------- text extraction
def test_html_to_text_strips_scripts_and_prefers_main():
    text = html_to_text(page(RULES, extra="nonce-123"))
    assert "nonce-123" not in text  # script, nav and footer dropped because <main> has content
    assert "var t" not in text and "p{}" not in text
    assert text.splitlines()[0] == "Policy"
    assert "  " not in text and "\n\n" not in text


def test_html_to_text_falls_back_to_whole_body_and_entities():
    html = "<html><body><div>Fair&nbsp;use &amp; copyright</div><div>" + "x " * 150 + "</div></body></html>"
    text = html_to_text(html)
    assert text.startswith("Fair use & copyright")


def test_html_to_text_tolerates_unclosed_head():
    html = "<html><head><title>t</title><body><p>" + "Rule. " * 60 + "</p></body></html>"
    assert html_to_text(html).startswith("Rule.")


def test_volatile_chrome_does_not_change_hash():
    assert content_hash(html_to_text(page(RULES, "a1"))) == content_hash(html_to_text(page(RULES, "b2")))


# ---------------------------------------------------------------- change detection
@respx.mock
def test_first_run_is_baseline_then_unchanged_then_changed(session, tmp_path):
    ra = respx.get(A.url).mock(return_value=httpx.Response(200, text=page(RULES)))
    respx.get(B.url).mock(return_value=httpx.Response(200, text=page(RULES[::-1])))

    first = run_check(session, tmp_path)
    assert [p.status for p in first.pages] == ["new", "new"]
    assert first.changed == []
    snaps = session.scalars(select(PolicySnapshot)).all()
    assert len(snaps) == 2 and not any(s.changed for s in snaps)
    path_a = latest_snapshot(session, A.name).snapshot_path
    assert path_a and path_a.endswith(".txt") and "Mass-produced" in open(path_a, encoding="utf-8").read()

    second = run_check(session, tmp_path, now=T0 + timedelta(days=31))
    assert [p.status for p in second.pages] == ["unchanged", "unchanged"]
    assert latest_snapshot(session, A.name).snapshot_path == path_a  # no duplicate file
    assert len(list((tmp_path / "snaps" / A.name).iterdir())) == 1

    ra.mock(return_value=httpx.Response(200, text=page(RULES[:2] + ["AI-generated content must be disclosed."])))
    third = run_check(session, tmp_path, now=T0 + timedelta(days=62))
    assert [p.page.name for p in third.changed] == [A.name]
    changed = third.changed[0]
    assert "+AI-generated content must be disclosed." in changed.diff
    assert "-Mass-produced" in changed.diff
    assert changed.previous_path == path_a and changed.snapshot_path != path_a
    snap = latest_snapshot(session, A.name)
    assert snap.changed is True and snap.content_hash == changed.content_hash
    assert [s.name for s in changed_since(session, T0 + timedelta(days=40))] == [A.name]

    audits = session.scalars(select(AuditLog).where(AuditLog.action == "policy.checked")).all()
    assert len(audits) == 3 and audits[-1].details["changed"] == [A.name]

    report = render_policy_report(third)
    assert "Changed since the last check" in report and "AI-generated content" in report
    out = write_policy_report(third, tmp_path / "r.md")
    assert out.read_text(encoding="utf-8") == report


@respx.mock
def test_one_failing_page_does_not_stop_the_others(session, tmp_path):
    respx.get(A.url).mock(return_value=httpx.Response(404))
    respx.get(B.url).mock(return_value=httpx.Response(200, text=page(RULES)))
    res = run_check(session, tmp_path)
    assert [p.status for p in res.pages] == ["failed", "new"]
    assert "404" in res.failed[0].error
    assert [s.name for s in session.scalars(select(PolicySnapshot)).all()] == [B.name]
    assert "Could not check" in render_policy_report(res)


@respx.mock
def test_transient_errors_are_retried(session, tmp_path):
    respx.get(A.url).mock(side_effect=[httpx.Response(503), httpx.ConnectError("reset"),
                                       httpx.Response(200, text=page(RULES))])
    res = run_check(session, tmp_path, pages=[A], retries=2)
    assert res.pages[0].status == "new"


@respx.mock
def test_retries_exhausted_is_a_failure(session, tmp_path):
    respx.get(A.url).mock(return_value=httpx.Response(503))
    res = run_check(session, tmp_path, pages=[A], retries=1)
    assert res.pages[0].status == "failed" and "2 attempts" in res.pages[0].error


@respx.mock
def test_login_wall_is_a_failure_not_a_change(session, tmp_path):
    respx.get(A.url).mock(return_value=httpx.Response(200, text="<html><body>Sign in</body></html>"))
    res = run_check(session, tmp_path, pages=[A])
    assert res.pages[0].status == "failed" and "consent or login wall" in res.pages[0].error
    assert session.scalars(select(PolicySnapshot)).all() == []


# ---------------------------------------------------------------- configuration
def test_default_pages_cover_the_scope():
    names = [p.name for p in POLICY_PAGES]
    assert len(names) == len(set(names))
    assert all(p.url.startswith("https://") for p in POLICY_PAGES)
    titles = " ".join(p.title.lower() for p in POLICY_PAGES)
    for topic in ("reused", "inauthentic", "copyright", "synthetic", "made for kids", "medical misinformation",
                  "advertiser-friendly", "unoriginal", "monetization"):
        assert topic in titles, topic
    assert {p.platform for p in POLICY_PAGES} == {"youtube", "meta"}


def test_load_policy_pages_override(tmp_path):
    assert load_policy_pages(tmp_path / "missing.yaml") == list(POLICY_PAGES)
    f = tmp_path / "pages.yaml"
    f.write_text("pages:\n  - {name: a, url: 'https://a.example', platform: youtube}\n", encoding="utf-8")
    assert load_policy_pages(f) == [PolicyPage("a", "a", "https://a.example", "youtube")]
    f.write_text("pages:\n  - {name: a, url: 'https://a'}\n  - {name: a, url: 'https://b'}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_policy_pages(f)
    f.write_text("pages:\n  - {title: no name}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="name"):
        load_policy_pages(f)
