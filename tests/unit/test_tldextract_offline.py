"""``tldextract`` must run offline so Presidio's EmailRecognizer never stalls.

In the AI service pod egress is DNS-only (NetworkPolicy) and ``/tmp`` is an
in-memory emptyDir. tldextract's default Public Suffix List download + FileLock
therefore hangs ~40s per request before timing out. ``configure_tldextract_offline``
switches it to the snapshot bundled in the package, with no cache and no lock."""

from __future__ import annotations

import pytest

from lethe_ai.pipeline.detectors.presidio_fr import configure_tldextract_offline

tldextract = pytest.importorskip("tldextract")


def test_offline_extractor_uses_no_suffix_list_urls() -> None:
    """No suffix-list URLs => no HTTPS fetch (and thus no FileLock on /tmp)."""
    configure_tldextract_offline()
    assert tldextract.extract.suffix_list_urls == ()


def test_offline_extractor_still_validates_tlds() -> None:
    """The bundled snapshot is enough to resolve real public suffixes offline."""
    configure_tldextract_offline()
    assert tldextract.extract("user@example.fr").suffix == "fr"
    assert tldextract.extract("a@b.co.uk").suffix == "co.uk"
    assert tldextract.extract("x@mail.example.com").suffix == "com"
