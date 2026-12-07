"""Offline reference metadata and citation helpers for BurstQPO.

The registry is intentionally bundled with the package so citations remain
available in notebooks, archived analyses, and offline environments.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "Reference",
    "REFERENCES",
    "references_for",
    "cite_for",
    "cited_by",
]


@dataclass(frozen=True)
class Reference:
    """Complete bibliographic metadata for a method or software dependency."""

    key: str
    title: str
    authors: tuple[str, ...]
    year: int
    journal: str | None = None
    volume: str | None = None
    pages: str | None = None
    doi: str | None = None
    url: str | None = None
    bibcode: str | None = None
    roles: tuple[str, ...] = ()
    methods: tuple[str, ...] = ()
    note: str | None = None
    entry_type: str = "article"

    def to_text(self) -> str:
        """Return a compact human-readable bibliography entry."""
        author_text = ", ".join(self.authors)
        citation = f"{author_text} ({self.year}). {self.title}."
        if self.journal:
            citation += f" {self.journal}"
        if self.volume:
            citation += f", {self.volume}"
        if self.pages:
            citation += f", {self.pages}"
        if self.doi:
            citation += f". https://doi.org/{self.doi}"
        elif self.url:
            citation += f". {self.url}"
        if self.note:
            citation += f" Note: {self.note}"
        return citation

    def to_bibtex(self) -> str:
        """Return a BibTeX entry suitable for a bibliography file."""
        authors = self.authors
        if authors and authors[-1].strip().lower() in {"et al.", "et al"}:
            authors = authors[:-1] + ("others",)
        fields = [
            f"  author = {{{' and '.join(authors)}}}",
            f"  title = {{{self.title}}}",
            f"  year = {{{self.year}}}",
        ]
        for name, value in (
            ("journal", self.journal), ("volume", self.volume),
            ("pages", self.pages), ("doi", self.doi), ("url", self.url),
        ):
            if value:
                fields.append(f"  {name} = {{{value}}}")
        return "@" + self.entry_type + "{" + self.key + ",\n" + ",\n".join(fields) + "\n}"


def _reference(key, title, authors, year, **kwargs):
    return Reference(key, title, tuple(authors), year, **kwargs)


REFERENCES = {
    "burstqpo_software": _reference(
        "burstqpo_software", "BurstQPO: reusable QPO period-search algorithms",
        ("LaoHTui",), 2026,
        url="https://github.com/LaoHTui/BurstQPO",
        roles=("software",), methods=("implementation",),
        note="Cite the primary method papers as well.", entry_type="software",
    ),
    "lomb1976": _reference(
        "lomb1976", "Least-squares frequency analysis of unequally spaced data",
        ("Lomb, N. R.",), 1976, journal="Astrophysics and Space Science",
        volume="39", pages="447-462", doi="10.1007/BF00648343",
        roles=("periodogram",), methods=("lsp",),
    ),
    "scargle1982": _reference(
        "scargle1982", "Studies in astronomical time series analysis. II - Statistical aspects of spectral analysis of unevenly spaced data",
        ("Scargle, J. D.",), 1982, journal="The Astrophysical Journal",
        volume="263", pages="835", doi="10.1086/160554",
        roles=("periodogram", "significance"), methods=("lsp",),
    ),
    "zechmeister2009": _reference(
        "zechmeister2009", "The generalised Lomb-Scargle periodogram. A new exact meaning of the floating mean and implications for exoplanet detection",
        ("Zechmeister, M.", "Kuerster, M."), 2009,
        journal="Astronomy & Astrophysics", volume="496", pages="577-584",
        doi="10.1051/0004-6361:200811296", roles=("generalized periodogram",),
        methods=("glsp",),
    ),
    "vanderplas2018": _reference(
        "vanderplas2018", "Understanding the Lomb-Scargle Periodogram",
        ("VanderPlas, J. T.",), 2018,
        journal="The Astrophysical Journal Supplement Series", volume="236",
        pages="16", doi="10.3847/1538-4365/aab766", roles=("review", "periodogram"),
        methods=("lsp", "glsp"),
    ),
    "baluev2008": _reference(
        "baluev2008", "Assessing the statistical significance of periodogram peaks",
        ("Baluev, R. V.",), 2008, journal="Monthly Notices of the Royal Astronomical Society",
        volume="385", pages="1279-1285", doi="10.1111/j.1365-2966.2008.12689.x",
        roles=("periodogram significance",), methods=("lsp", "glsp"),
    ),
    "foster1996": _reference(
        "foster1996", "Wavelets for period analysis of unevenly sampled time series",
        ("Foster, G.",), 1996, journal="The Astronomical Journal", volume="112",
        pages="1709", doi="10.1086/118137", roles=("time-frequency",), methods=("wwz",),
    ),
    "huang1998": _reference(
        "huang1998", "The empirical mode decomposition and the Hilbert spectrum for nonlinear and non-stationary time series",
        ("Huang, N. E.", "Shen, Z.", "Long, S. R.", "Wu, M. C.", "Shih, H. H.", "Zheng, Q.", "Yen, N.-C.", "Tung, C. C.", "Liu, H. H."),
        1998, journal="Proceedings of the Royal Society A", volume="454", pages="903-995",
        doi="10.1098/rspa.1998.0193", roles=("time-frequency", "empirical mode decomposition"),
        methods=("hht", "emd"),
    ),
    "yan2024": _reference(
        "yan2024", "A promising method for breaking the logjam of time-frequency analysis in astronomy",
        ("Yan, S.-P.", "Ji, L.", "Zhang, P.", "Liu, S.-M.", "Lu, L.", "Long, M."),
        2024, journal="RASTAI", volume="3", pages="56-65",
        doi="10.1093/rasti/rzae001", roles=("time-frequency", "astronomical signal processing"),
        methods=("phht",),
    ),
    "jurkevich1971": _reference(
        "jurkevich1971", "A method of computing periods of cyclic phenomena",
        ("Jurkevich, I.",), 1971, journal="Astrophysics and Space Science",
        volume="13", pages="154-167", doi="10.1007/BF00656321", roles=("period search",), methods=("jurkevich",),
    ),
    "edelson1988": _reference(
        "edelson1988", "The discrete correlation function - A new method for analyzing unevenly sampled variability data",
        ("Edelson, R. A.", "Krolik, J. H."), 1988, journal="The Astrophysical Journal",
        volume="333", pages="646", doi="10.1086/166773", roles=("discrete correlation function",), methods=("dcf",),
    ),
    "buccheri1983": _reference(
        "buccheri1983", "Search for pulsed gamma-ray emission from radio pulsars",
        ("Buccheri, R.", "et al."), 1983, journal="Astronomy & Astrophysics",
        volume="128", pages="245-251", roles=("event periodicity",), methods=("z2n",),
    ),
    "kerr2011": _reference(
        "kerr2011", "Improving sensitivity to weak pulsations with photon probability weighting",
        ("Kerr, M." ,), 2011, journal="The Astrophysical Journal", volume="732",
        pages="38", doi="10.1088/0004-637X/732/1/38", roles=("event periodicity",), methods=("z2n",),
    ),
    "norris1996": _reference(
        "norris1996", "Attributes of Pulses in Long Bright Gamma-Ray Bursts",
        ("Norris, J. P.", " et al."), 1996, journal="The Astrophysical Journal",
        volume="459", pages="393", doi="10.1086/176902", roles=("burst pulse model",), methods=("fred",),
    ),
    "vaughan2005": _reference(
        "vaughan2005", "A simple test for periodic signals in red noise",
        ("Vaughan, S.",), 2005, journal="Astronomy & Astrophysics", volume="431",
        pages="391-403", doi="10.1051/0004-6361:20041453", roles=("red-noise significance",), methods=("significance",),
    ),
    "vaughan2010": _reference(
        "vaughan2010", "A Bayesian test for periodic signals in red noise",
        ("Vaughan, S.",), 2010, journal="Monthly Notices of the Royal Astronomical Society",
        volume="402", pages="307-320", doi="10.1111/j.1365-2966.2009.15868.x", roles=("red-noise significance",), methods=("significance",),
    ),
    "huppenkothen2013": _reference(
        "huppenkothen2013", "Quasi-periodic oscillations in short magnetar bursts",
        ("Huppenkothen, D.", "et al."), 2013, journal="The Astrophysical Journal",
        volume="768", pages="87", doi="10.1088/0004-637X/768/1/87", roles=("burst QPO",), methods=("significance", "z2n"),
    ),
    "hubner2022_apjs": _reference(
        "hubner2022_apjs", "Pitfalls of Periodograms: The Nonstationarity Bias in the Analysis of Quasiperiodic Oscillations",
        ("Hubner, M.", "et al."), 2022, journal="The Astrophysical Journal Supplement Series",
        volume="259", pages="32", doi="10.3847/1538-4365/ac49ec", roles=("QPO Gaussian process",), methods=("gp", "qpo"),
    ),
    "hubner2022_apj": _reference(
        "hubner2022_apj", "Searching for Quasi-periodic Oscillations in Astrophysical Transients Using Gaussian Processes",
        ("Hubner, M.", "et al."), 2022, journal="The Astrophysical Journal",
        volume="936", pages="17", doi="10.3847/1538-4357/ac7959", roles=("nonstationary QPO",), methods=("significance",),
    ),
    "foremanmackey2013": _reference(
        "foremanmackey2013", "emcee: The MCMC Hammer",
        ("Foreman-Mackey, D.", "et al."), 2013, journal="Publications of the Astronomical Society of the Pacific",
        volume="125", pages="306-312", doi="10.1086/670067", roles=("software",), methods=("mcmc",),
    ),
    "foremanmackey2017": _reference(
        "foremanmackey2017", "Fast and scalable Gaussian process modeling with applications to astronomical time series",
        ("Foreman-Mackey, D.", "et al."), 2017, journal="The Astronomical Journal", volume="154",
        pages="220", doi="10.3847/1538-3881/aa9332", roles=("Gaussian process",), methods=("gp",),
    ),
    "skilling2006": _reference(
        "skilling2006", "Nested sampling for general Bayesian computation",
        ("Skilling, J.",), 2006, journal="Bayesian Analysis", volume="1", doi="10.1214/06-BA127", roles=("nested sampling",), methods=("evidence",),
    ),
    "speagle2020": _reference(
        "speagle2020", "dynesty: a dynamic nested sampling package for estimating Bayesian posteriors and evidences",
        ("Speagle, J. S.",), 2020, journal="Monthly Notices of the Royal Astronomical Society", volume="493",
        pages="3132-3158", doi="10.1093/mnras/staa278", roles=("software", "nested sampling"), methods=("evidence",),
    ),
    "phipson2010": _reference(
        "phipson2010", "Permutation p-values should never be zero: calculating exact p-values when permutations are randomly drawn",
        ("Phipson, B.", "Smyth, G. K."), 2010, doi="10.2202/1544-6115.1585", roles=("simulation p-value",), methods=("significance",),
    ),
}


def references_for(keys: str | Iterable[str]) -> tuple[Reference, ...]:
    """Resolve one or more reference keys into immutable metadata objects."""
    if isinstance(keys, str):
        keys = (keys,)
    resolved = []
    for key in keys:
        if key not in REFERENCES:
            raise KeyError(f"unknown reference key: {key}")
        resolved.append(REFERENCES[key])
    return tuple(resolved)


def cite_for(keys: str | Iterable[str], *, style="text") -> str:
    """Format one or more references as ``text`` or ``bibtex``."""
    references = references_for(keys)
    if style == "text":
        return "\n".join(reference.to_text() for reference in references)
    if style == "bibtex":
        return "\n\n".join(reference.to_bibtex() for reference in references)
    raise ValueError("style must be 'text' or 'bibtex'")


def cited_by(*keys):
    """Decorate a callable with ``references``, ``cite`` and ``refer_paper``."""
    references_for(keys)

    def decorate(function):
        function.reference_keys = tuple(keys)
        function.references = lambda: references_for(function.reference_keys)
        function.cite = lambda style="text": cite_for(function.reference_keys, style=style)
        function.refer_paper = function.references
        return function

    return decorate


class ReferenceMixin:
    """Mixin giving result objects the same citation API as functions."""

    _reference_keys = ()

    @property
    def reference_keys(self):
        """Return the registry keys relevant to this result object."""
        return tuple(self._reference_keys)

    def references(self):
        """Return structured metadata for references relevant to this result."""
        return references_for(self.reference_keys)

    def cite(self, style="text"):
        """Format references as human-readable text or BibTeX."""
        return cite_for(self.reference_keys, style=style)

    def refer_paper(self):
        """Compatibility alias for :meth:`references`."""
        return self.references()
