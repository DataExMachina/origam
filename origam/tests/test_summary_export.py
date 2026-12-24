"""The summary() export formats: markdown and html (#the user request)."""

import io

import numpy as np
import pytest

from origam import LinearGAM, s


@pytest.fixture()
def fitted_gam():
    rng = np.random.default_rng(0)
    X = np.linspace(0, 5, 80).reshape(-1, 1)
    y = np.sin(X[:, 0]) + rng.normal(scale=0.1, size=80)
    return LinearGAM(s(0, n_splines=12)).fit(X, y)


def test_summary_markdown_export(fitted_gam):
    md = fitted_gam.summary(format="markdown")
    assert isinstance(md, str)
    assert "| Statistic | Value |" in md
    assert "|---|---|" in md
    assert "Effective DoF" in md
    assert "Feature Function" in md
    assert "Significance codes" in md
    assert "behave correctly for un-penalized models" in md
    # the content parity with the machine-readable dict
    d = fitted_gam.summary(return_dict=True)
    assert str(d["edof"])[:6] in md


def test_summary_html_export(fitted_gam):
    html = fitted_gam.summary(format="html")
    assert isinstance(html, str)
    assert "<table>" in html and "</table>" in html
    assert "Feature Function" in html
    assert "Effective DoF" in html
    assert "Significance codes" in html


def test_summary_format_invalid(fitted_gam):
    with pytest.raises(ValueError, match="format"):
        fitted_gam.summary(format="latex")


def test_summary_text_default_unchanged(fitted_gam, capsys):
    result = fitted_gam.summary()
    assert result is None
    out = capsys.readouterr().out
    assert "Effective DoF" in out
    assert "Significance codes" in out
    assert "|" not in out.split("Feature Function")[0]


def test_summary_format_and_return_dict_interaction(fitted_gam):
    # return_dict applies to the text format only; markdown ignores it
    md = fitted_gam.summary(format="markdown", return_dict=True)
    assert isinstance(md, str)
    assert not isinstance(md, dict)


def test_summary_markdown_to_file(fitted_gam):
    buf = io.StringIO()
    result = fitted_gam.summary(file=buf, format="markdown")
    assert result is None
    assert "| Statistic | Value |" in buf.getvalue()
