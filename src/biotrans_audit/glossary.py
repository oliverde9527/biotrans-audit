"""Controlled terminology loader and deterministic word-boundary matcher (v0.5, two-tier architecture).

Supports:
- tier_level: "A_GATE" (injected into the translation prompt AND enforced by the deterministic audit gate)
- tier_level: "B_PROMPT_ONLY" (prompt only; skipped by the audit gate)
- exclude_context: regex spans of a DIFFERENT sense of the same string (e.g. 'PD-1' for PD = progressive
  disease, 'HR+' / 'hormone receptor' for HR = hazard ratio). Since v0.3.1 these spans are MASKED, not used
  to switch the whole paragraph off: a paragraph mentioning both 'HR+ status' and a hazard ratio is still
  checked for the hazard ratio (remediation R05).
- companion_en: concepts whose legitimate presence in the source makes a forbidden Chinese rendering
  acceptable. Since v0.3.1 load_glossary() also DERIVES companions: for each forbidden string F of term T,
  the English forms of every other term whose zh_preferred contains F are added (e.g. PFS forbids 总生存期,
  so 'overall survival' / 'OS' become PFS companions automatically). Acronym-only companion lists produced
  guaranteed false positives on correct translations (red-team probe P1: 119 / 3,012 train paragraphs).
- zh_accepted: additional target renderings accepted as correct by the preferred-term checks.
- abbrev_senses (glossary v0.5): which abbreviations of the term have other meanings and how the document shows which one
  it uses (TTR = time to response / transthyretin). term_readings() decides per mention, for the prompt and for the gate.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

TIER_A_GATE = "A_GATE"
TIER_B_PROMPT_ONLY = "B_PROMPT_ONLY"


# ---------------------------------------------------------------- what an abbreviation means in THIS document (v0.5)
# One place for the prompt and the gate. A term of glossary v0.5 lists its abbreviations under `abbrev_senses`; for each one the
# entry names other common meanings and the wording that tells them apart. Older glossary files carry no such entries and behave
# exactly as before. Order of evidence for one occurrence:
#   1. the document binds a full name to it ('transthyretin (TTR)')         -> decided for every mention, before or after; words around it
#      ('median', 'detected', '%') cannot overrule that. Two meanings bound in one document: the wording, else the nearest definition.
#   2. the wording it stands in ('PK/PD', 'OS eye', 'median OS')            -> decided
#   3. telling words near it, a telling use elsewhere in the document, its full name anywhere -> decided where only one
#      meaning has any; for another meaning, a word far away in the document is only a hint (UNCERTAIN)
#   4. nothing: UNCERTAIN for an abbreviation that needs proof (`ambiguous`: short, or with a known second meaning), because a
#      second meaning may exist that nobody listed; a longer one keeps the glossary's meaning.
# Only 1 and 2 count as written in the source (SenseReading.written); a full name that merely occurs somewhere in the
# document ('heart rate' in a paper whose HR is a hazard ratio) never does.
SENSE_OWN, SENSE_OTHER, SENSE_UNCERTAIN = "own", "other", "uncertain"
_STOP = frozenset("a an and as at by for from in into of on or per the to via with within".split())
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'s)?")
_FULL_NAME = re.compile(r"[a-z]{4}")  # 'overall survival', 'pharmacokinetics', not 'HbA1c' or 'PFS'
_NEAR = 60  # characters on either side


@dataclass(frozen=True)
class OtherSense:
    en: str
    names: tuple[re.Pattern[str], ...]    # ways to spell this meaning out
    at: tuple[re.Pattern[str], ...]       # wording that contains the abbreviation itself
    words: tuple[re.Pattern[str], ...]    # telling words around it
    zh: tuple[str, ...]                   # Chinese renderings that belong to this meaning only


@dataclass(frozen=True)
class AbbrevSense:
    abbr: str
    ambiguous: bool = False               # needs positive evidence, see needs_proof()
    own_names: tuple[str, ...] = ()       # spelled-out forms of the glossary meaning, besides the aliases of the term
    open_names: tuple[str, ...] = ()      # spelled out, but still open ('area under the curve')
    own_at: tuple[re.Pattern[str], ...] = ()
    own_words: tuple[re.Pattern[str], ...] = ()
    others: tuple[OtherSense, ...] = ()


@dataclass(frozen=True)
class SenseReading:
    sense: str            # SENSE_*
    evidence: str         # full name | wording | definition | nearest definition | near | paragraph | document | default | conflict | none
    label: str = ""       # the other meaning, when known

    @property
    def written(self) -> bool:
        """The source says so in words bound to the abbreviation, not by a telling word elsewhere."""
        return self.evidence in ("full name", "wording", "definition")


SHORT_ABBREVIATION = 4  # letters


def needs_proof(abbr: str, second_meaning: bool = False) -> bool:
    """Short abbreviations without digit or hyphen may have a second meaning that nobody listed (PD-L1 and HER2 are fixed names)."""
    return second_meaning or sum(c.isalpha() for c in abbr) <= SHORT_ABBREVIATION and not re.search(r"[\d-]", abbr)


@dataclass(frozen=True)
class GlossaryTerm:
    id: str
    en: str
    en_aliases: tuple[str, ...]
    zh_preferred: str
    zh_forbidden: tuple[str, ...]
    companion_en: tuple[str, ...]
    domain: tuple[str, ...]
    source: str
    tier_level: str = TIER_A_GATE
    exclude_context: tuple[str, ...] = ()
    zh_accepted: tuple[str, ...] = ()
    derived_companions: tuple[str, ...] = ()
    abbrev_senses: tuple[AbbrevSense, ...] = ()
    built_on: tuple[GlossaryTerm, ...] = field(default=(), repr=False)  # terms whose abbreviation is part of a name of this one: 'median DoR'
    conditional: bool = False  # prompt only: the paragraph does not show which meaning the abbreviation has
    _patterns: tuple[re.Pattern[str], ...] = field(init=False, repr=False)
    _companion_patterns: tuple[re.Pattern[str], ...] = field(init=False, repr=False)
    _exclude_patterns: tuple[re.Pattern[str], ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        all_en = (self.en,) + self.en_aliases
        patterns = tuple(_compile_en_pattern(tok) for tok in all_en if tok)
        comps = tuple(dict.fromkeys(self.companion_en + self.derived_companions))
        comp_patterns = tuple(_compile_en_pattern(tok, plural=True) for tok in comps if tok)
        excl_patterns = tuple(re.compile(pat, re.IGNORECASE) for pat in self.exclude_context if pat)
        object.__setattr__(self, "_patterns", patterns)
        object.__setattr__(self, "_companion_patterns", comp_patterns)
        object.__setattr__(self, "_exclude_patterns", excl_patterns)

    @property
    def is_gate_enforced(self) -> bool:
        return self.tier_level == TIER_A_GATE

    @property
    def target_forms(self) -> tuple[str, ...]:
        """Target strings that count as a correct rendering: preferred, accepted, and source forms
        (keeping 'BIRC' or 'PFS' verbatim in the Chinese text is legitimate)."""
        return tuple(dict.fromkeys((self.zh_preferred,) + self.zh_accepted + (self.en,) + self.en_aliases))

    def _residual(self, src_text: str) -> str:
        """Source text with other-sense spans masked (exclude_context)."""
        residual = src_text
        for ep in self._exclude_patterns:
            residual = ep.sub(lambda m: " " * len(m.group(0)), residual)
        return residual

    def matches_source(self, src_text: str) -> bool:
        residual = self._residual(src_text)
        return any(p.search(residual) is not None for p in self._patterns)

    def match_spans(self, src_text: str) -> list[tuple[int, int]]:
        residual = self._residual(src_text)
        return [m.span() for p in self._patterns for m in p.finditer(residual)]

    def has_companion_in_source(self, src_text: str) -> bool:
        if not self._companion_patterns:
            return False
        # Mask the term's own spans first so superstrings (e.g. 'subdistribution hazard ratio')
        # do not self-match a shorter companion pattern ('hazard ratio').
        # A companion that only partly overlaps the term ('Serious adverse events' inside 'Serious adverse
        # events of special interest') is a real co-occurring concept; one fully inside the term's own span
        # ('hazard ratio' inside 'subdistribution hazard ratio') is not.
        own = [m.span() for pat in self._patterns for m in pat.finditer(src_text)]
        for p in self._companion_patterns:
            for m in p.finditer(src_text):
                s, e = m.span()
                if not any(os_ <= s and e <= oe for os_, oe in own):
                    return True
        return False

    def rendered_in(self, tgt_text: str) -> bool:
        return any(f and f in tgt_text for f in self.target_forms)


def _compile_en_pattern(token: str, plural: bool = False) -> re.Pattern[str]:
    is_acronym = len(token) <= 5 and any(c.isupper() for c in token)
    flags = 0 if is_acronym else re.IGNORECASE
    escaped = re.escape(token)
    if plural:
        # Gate v0.5.2: companion words also match their regular English plural on the last word
        # ('investigator' -> 'investigators', 'assessment' -> 'assessments', 'biopsy' -> 'biopsies',
        # 'BICR' -> 'BICRs'). Term patterns themselves are unchanged.
        if not is_acronym and re.search(r"[^aeiou]y$", token, re.IGNORECASE):
            escaped = re.escape(token[:-1]) + "(?:y|ies)"
        elif not is_acronym and re.search(r"(?:s|x|z|ch|sh)$", token, re.IGNORECASE):
            escaped += "(?:es)?"
        elif token[-1:].isalpha():
            escaped += "s?"
    return re.compile(rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])", flags)


def derive_companions(terms: list[GlossaryTerm]) -> list[GlossaryTerm]:
    """Add, for each forbidden string F of a term, the English forms of every other A_GATE term whose
    zh_preferred or zh_accepted contains F. Returns new GlossaryTerm objects.

    Gate v0.5 candidate: only A_GATE terms may lend companions. A B_PROMPT_ONLY term is a translation
    hint the gate never checks; its renderings must not switch off an A_GATE forbidden-rendering check
    (e.g. a prompt-only 'sustained complete remission' -> 持续完全缓解 would otherwise exempt the
    forbidden 完全缓解 of the A_GATE response terms whenever its English form is in the source)."""
    out = []
    for t in terms:
        if not t.zh_forbidden:
            out.append(t)
            continue
        own = {t.en.lower(), *(a.lower() for a in t.en_aliases)}
        extra: list[str] = []
        for bad in t.zh_forbidden:
            for u in terms:
                if u.id == t.id or not u.is_gate_enforced:
                    continue
                if any(bad in z for z in (u.zh_preferred,) + u.zh_accepted if z):
                    for form in (u.en,) + u.en_aliases:
                        if form and form.lower() not in own:
                            extra.append(form)
        out.append(replace(t, derived_companions=tuple(dict.fromkeys(extra))) if extra else t)
    return out


def _sense_entries(raw: list[dict[str, Any]] | None) -> tuple[AbbrevSense, ...]:
    def rx(xs: Any) -> tuple[re.Pattern[str], ...]:
        return tuple(re.compile(x) for x in xs or ())

    return tuple(AbbrevSense(abbr=str(e["abbr"]), ambiguous=needs_proof(str(e["abbr"]), bool(e.get("ambiguous") or e.get("other_senses"))), own_names=tuple(e.get("own_names") or ()),
                             open_names=tuple(e.get("open_names") or ()), own_at=rx(e.get("own_at")), own_words=rx(e.get("own_words")),
                             others=tuple(OtherSense(en=str(o["en"]), names=rx(o.get("names")), at=rx(o.get("at")), words=rx(o.get("words")),
                                                     zh=tuple(o.get("zh") or ())) for o in e.get("other_senses") or ()))
                 for e in raw or ())


def _with_inner_terms(term: GlossaryTerm, terms: list[GlossaryTerm]) -> GlossaryTerm:
    if not term.abbrev_senses:
        return term
    tokens = {w for n in (term.en, *term.en_aliases) if " " in n or "-" in n for w in re.findall(r"[A-Za-z0-9]+", n)}
    inner = tuple(t for t in terms if t.id != term.id and any(e.abbr in tokens for e in t.abbrev_senses))
    return replace(term, built_on=inner) if inner else term


def _stems(name: str) -> tuple[str, ...]:
    """Content words of a name in one spelling: case, hyphens, plurals and British forms do not count."""
    out = []
    for w in re.findall(r"[a-z]+|\d+", re.sub(r"['’]s\b", "", name.lower())):
        if w not in _STOP:
            w = re.sub(r"uses$", "us", w)
            w = w.replace("remission", "response").replace("minimum", "minimal").replace("centre", "center").replace("ical", "ic").replace("tumour", "tumor").replace("haem", "hem").replace("aemia", "emia").replace("oedema", "edema").replace("randomis", "randomiz")
            out.append(w if w.endswith(("ss", "sis", "us")) else re.sub(r"(?<=[a-z]{2})ies$", "y", w) if w.endswith("ies") else re.sub(r"(?<=[a-z]{3})s$", "", w))
    return tuple(out)


def _spells(words: list[str], abbr: str) -> tuple[bool, bool]:
    """(the letters of abbr run through these words in order, the run is a spelling-out). A letter is a word initial, or stands inside a
    word that already gave one ('pharmacoKinetics'). A spelling-out uses every content word; if all letters are initials, one word may be
    left over from three letters on, two from four letters on ('Dental Anxiety and Fear Survey (DFS)'). Numbers do not count
    ('COVID-19-associated')."""
    letters = [c.lower() for c in abbr if c.isalnum()]
    lowered = [w.lower() for w in words]

    def walk(i: int, w: int, pos: int, used: frozenset[int], inside: bool) -> tuple[frozenset[int], bool] | None:
        if i == len(letters):
            return used, inside
        for k in range(w + 1, len(lowered)):  # initials first: 'Partial Response', not 'PaRtial'
            if lowered[k][0] == letters[i] and (got := walk(i + 1, k, 0, used | {k}, inside)) is not None:
                return got
        if w >= 0 and (p := lowered[w].find(letters[i], pos + 1)) > 0:
            return walk(i + 1, w, p, used, True)
        return None

    if not lowered or lowered[0][0] != letters[0]:
        return False, False
    got = walk(1, 0, 0, frozenset({0}), False)
    if got is None:
        return False, False
    used, inside = got
    left_over = sum(k not in used and w not in _STOP and not (w.isdigit() and not any(c.isdigit() for c in abbr)) for k, w in enumerate(lowered))
    return True, left_over <= (0 if inside else max(0, len(letters) - 2) if len(letters) < 5 else 2)


def _long_form(text: str, abbr: str, before: bool) -> tuple[str, bool] | None:
    """The run of words next to the abbreviation that spells it, as (words, strict): the shortest one in front of it, the
    longest one behind it (there the bracket or the comma already ends the name)."""
    words = [(m.group(), m.start(), m.end()) for m in _WORD_RE.finditer(text)]
    loose = None
    sizes = range(1, min(len(words), len(abbr) + 8) + 1)
    for n in sizes if before else reversed(sizes):
        run = words[-n:] if before else words[:n]
        if run[0][0].lower() in _STOP or run[-1][0].lower() in _STOP:
            continue
        ok, strict = _spells([w for w, _, _ in run], abbr)
        if ok:
            found = text[run[0][1]:run[-1][2]]
            if n == 1 and len(found) < max(6, 2 * len(abbr)):
                continue
            if strict:
                return found, True
            loose = loose or (found, False)
    return loose


_INTRO = (r"(?:(?:hereafter|henceforth|hereinafter|abbreviated|abbreviation|referred|known|called|termed|denoted|designated|defined|to|as|by|also|"
          r"or|the|i\.e\.|is|was|in\s+short|for\s+short)[\s,:]*)*")
_QUOTE = r"[\"'“”‘’]?"


@lru_cache(maxsize=4096)
def abbreviation_definitions(text: str, abbr: str) -> tuple[tuple[int, int, str, bool], ...]:
    """Places where the text spells the abbreviation out: (start, end of the abbreviation, words, a complete spelling-out).
    'full name (ABBR)', 'full name (hereafter ABBR)', 'full name [ABBR; ...]', 'ABBR (full name)', 'ABBR = full name', 'full name, hereafter ABBR',
    'ABBR, full name,' and 'full name, ABBR,'; the last two not in an enumeration ('PFS, OS, other symptoms, and pain')."""
    out = []
    core = r"[-\s]?".join(re.escape(p) for p in re.split(r"[-\s]", abbr))
    for m in re.finditer(rf"(?<![A-Za-z0-9-]){core}s?(?![A-Za-z0-9]|-[A-Za-z0-9])", text):
        left, right = text[max(0, m.start() - 200):m.start()], text[m.end():m.end() + 200]
        got = None
        if b := re.search(rf"[(\[]\s*(?:[^()\[\]]{{0,40}}[,;/]\s*)?{_INTRO}{_QUOTE}$", left, re.IGNORECASE):  # 'full name (ABBR' / 'full name (US name; ABBR'
            got = _long_form(re.split(r"[.;:](?=\s)|[()\[\]]", left[:b.start()])[-1], abbr, True)
            if not got and (inside := re.search(rf"[(\[]([^()\[\]]{{4,}}?)[,;:]?\s*{_INTRO}{_QUOTE}$", left, re.IGNORECASE)):  # '(full name, ABBR)'
                got = _long_form(re.split(r"[;:]", inside.group(1))[-1], abbr, True)
        if not got and (a := re.match(rf"{_QUOTE}\s*[(\[]\s*([^()\[\]]{{4,160}})", right)):  # 'ABBR (full name)'
            got = _long_form(re.split(r"[;,:](?=\s|$)", a.group(1))[0], abbr, False)
        if not got and (a := re.match(rf"{_QUOTE}\s*(?:=|:|\b(?:denotes|indicates|means|stands\s+for|refers\s+to|is\s+defined\s+as|is\s+short\s+for)\b)\s*(?:the\s+)?([^,;:.()\[\]]{{4,120}})", right)):
            got = _long_form(a.group(1), abbr, False)
        if not got and (c := re.search(rf"([^,;:.()\[\]]{{4,120}})[,\s–—-]+(?:hereafter|henceforth|hereinafter|abbreviated|in\s+short|for\s+short|or\s+simply)\b[\s,]*{_INTRO}{_QUOTE}$", left, re.IGNORECASE)):
            got = _long_form(c.group(1), abbr, True)
        listed = re.search(r"[A-Z]{2,}s?\s*,\s*$", left) or re.match(r"\s*,?\s*(?:and|or)\b", right)
        if not got and not listed and (a := re.match(r"\s*,\s*([^,;:.()\[\]]{4,120})(?=[,;.)]|$)(?!,\s*(?:and|or)\b)", right)):  # 'ABBR, full name,'
            got = _long_form(a.group(1), abbr, False)
        if not got and not listed and not re.match(r"\s*,\s*(?:and|or)\b", right) and (c := re.search(r"([^,;:.()\[\]]{4,120}),\s*$", left)):  # 'full name, ABBR,'
            got = _long_form(c.group(1), abbr, True)
        if got:
            out.append((m.start(), m.end(), *got))
    return tuple(out)


def _definition_reading(term: GlossaryTerm, entry: AbbrevSense, words: str, strict: bool) -> SenseReading | None:
    """Does this spelling give the glossary's meaning, another one, or neither for certain? What counts is whether the name is the glossary's:
    all of its words are there ('duration of overall response'); a name that shares only some of them ('depth of response') is another one."""
    for o in entry.others:
        if any(p.search(words) for p in o.names):
            return SenseReading(SENSE_OTHER, "definition", o.en)
    got = _stems(words)
    if any(got[-len(s):] == s for n in entry.open_names if (s := _stems(n))):
        return None
    names = [s for n in (term.en, *term.en_aliases, *entry.own_names) if n != entry.abbr and _FULL_NAME.search(n) and (s := _stems(n))]
    if any(set(s) <= set(got) for s in names):
        return SenseReading(SENSE_OWN, "definition")
    if any(w.rstrip("s") in entry.abbr for w in re.findall(r"\b[A-Z][A-Z0-9]+s?\b", words)):  # 'serious AEs (SAE)', 'PASI 90 (PASI ...)'
        return None
    if strict and (len(got) > 1 or len([c for c in entry.abbr if c.isalnum()]) > 2):
        return SenseReading(SENSE_OTHER, "definition", " ".join(words.split()))
    return None


def _bound_names(term: GlossaryTerm, entry: AbbrevSense, text: str) -> list[tuple[int, int, SenseReading]]:
    """Known names tied to the abbreviation although its letters do not come from them: 'OS = left eye', 'OS (left eye)', 'left eye (OS)'."""
    out = []
    for m in re.finditer(rf"(?<![A-Za-z0-9-]){re.escape(entry.abbr)}s?(?![A-Za-z0-9]|-[A-Za-z0-9])", text):
        left, right = text[max(0, m.start() - 80):m.start()], text[m.end():m.end() + 80]
        after = re.match(r"\s*(?:=|:|[(\[]|\b(?:denotes|indicates|means|refers\s+to|stands\s+for)\b)\s*(?:the\s+)?", right)
        before = re.search(r"\s*[(\[]\s*$", left)
        for o in entry.others:
            if after and any(p.match(right, after.end()) for p in o.names) or before and any(
                    n.end() == before.start() for p in o.names for n in p.finditer(left)):
                out.append((m.start(), m.end(), SenseReading(SENSE_OTHER, "definition", o.en)))
                break
    return out


def _overlaps(patterns: tuple[re.Pattern[str], ...], text: str, start: int, end: int) -> bool:
    lo = max(0, start - 80)
    return any(m.start() < end and m.end() > start for p in patterns for m in p.finditer(text, lo, min(len(text), end + 80)))


@lru_cache(maxsize=4096)
def _own_patterns(term: GlossaryTerm, entry: AbbrevSense) -> tuple[re.Pattern[str], ...]:
    return entry.own_words + tuple(re.compile(r"[-\s]+".join(map(re.escape, re.split(r"[-\s]+", n))), re.IGNORECASE)
                                   for n in (term.en, *term.en_aliases, *entry.own_names) if _FULL_NAME.search(n) and n not in entry.open_names)


@lru_cache(maxsize=65536)
def _defined(term: GlossaryTerm, entry: AbbrevSense, part: str) -> tuple[tuple[int, int, SenseReading], ...]:
    """Every definition of the abbreviation in this text, in order. Asked for each mention of it with the same document."""
    found = [(d[0], d[1], r) for d in abbreviation_definitions(part, entry.abbr) if (r := _definition_reading(term, entry, *d[2:]))]
    return tuple(sorted(found + _bound_names(term, entry, part), key=lambda x: x[0]))


@lru_cache(maxsize=65536)
def _clues(term: GlossaryTerm, entry: AbbrevSense, part: str, at: bool, words: bool) -> tuple[bool, OtherSense | None]:
    """(something in this text speaks for the glossary's meaning, the first other meaning something speaks for)."""
    own = _own_patterns(term, entry)
    return (any(p.search(part) for p in (own if words else own[len(entry.own_words):]) + (entry.own_at if at else ())),
            next((o for o in entry.others if any(p.search(part) for p in o.words + o.names + (o.at if at else ()))), None))


def _read_occurrence(term: GlossaryTerm, entry: AbbrevSense, text: str, start: int, end: int, doc: str) -> SenseReading:
    here, whole = _defined(term, entry, text), [r for *_, r in _defined(term, entry, doc)]
    if tied := next((r for s, e, r in here if s < end and e > start), None):
        return tied
    meanings = {r.sense for r in whole}
    if meanings == {SENSE_OTHER}:  # the document says what it means: no word around a mention overrules that
        return whole[0]
    mine_here = _overlaps(entry.own_at, text, start, end)
    if other := next((o for o in entry.others if _overlaps(o.at, text, start, end)), None):
        return SenseReading(SENSE_UNCERTAIN, "conflict", other.en) if mine_here else SenseReading(SENSE_OTHER, "wording", other.en)
    if meanings == {SENSE_OWN}:
        return whole[0]
    near = text[max(0, start - _NEAR):start] + " \x00 " + text[end:end + _NEAR]
    if whole:  # both meanings are defined: the nearest definition in the paragraph counts unless the words nearby speak for the other one
        before = [r for s, _, r in here if s < start] or [r for *_, r in here][:1]
        mine, other = _clues(term, entry, near, False, True)
        lean = SENSE_OWN if mine_here or mine and not other else SENSE_OTHER if other and not mine else None
        if before and lean in (None, before[-1].sense):
            return SenseReading(before[-1].sense, "nearest definition", before[-1].label)
        return SenseReading(SENSE_UNCERTAIN, "conflict", next(r.label for r in whole if r.sense == SENSE_OTHER)) if before or not lean else SenseReading(
            lean, "near", other.en if other else "")
    if mine_here:
        return SenseReading(SENSE_OWN, "wording")
    if not entry.ambiguous:
        return SenseReading(SENSE_OWN, "default")
    for scope, part in (("near", near), ("paragraph", text), ("document", doc)):
        # further away, a telling use of the abbreviation elsewhere counts; in the rest of the document only that and the full name do
        mine, other = _clues(term, entry, part, scope != "near", scope == "near")
        if mine and other:
            return SenseReading(SENSE_UNCERTAIN, "conflict", other.en)
        if other:  # a word somewhere in the document is a hint, not a meaning
            return SenseReading(SENSE_UNCERTAIN if scope == "document" else SENSE_OTHER, scope, other.en)
        if mine:
            return SenseReading(SENSE_OWN, scope)
    return SenseReading(SENSE_UNCERTAIN, "none")


@lru_cache(maxsize=65536)
def _readings(term: GlossaryTerm, text: str, doc: str) -> tuple[SenseReading, ...]:
    # wording that exclude_context masks ('HR+', 'mean (SD)') is a mention with another meaning, unless it is part of a longer name (PD-1)
    masked = [m.span() for p in term._exclude_patterns for m in p.finditer(text)]
    out = []
    for form, pattern in zip((term.en, *term.en_aliases), term._patterns):
        entry = next((e for e in term.abbrev_senses if e.abbr == form or form in e.open_names), None)
        if entry and entry.abbr == form:  # 'two DFSs': the term itself is matched in the singular only, a mention with another meaning counts in both
            for m in re.finditer(rf"(?<![A-Za-z0-9]){re.escape(form)}s(?![A-Za-z0-9])", text):
                if (r := _read_occurrence(term, entry, text, *m.span(), doc)).sense == SENSE_OTHER and r.evidence == "definition":
                    out.append(r)
        for m in pattern.finditer(text):
            if any(s < m.end() and m.start() < e for s, e in masked):
                if entry and entry.others and not re.match(r"-\(?L?\)?\d|-L|-\(L|-lig", text[m.end():m.end() + 4]):
                    r = _read_occurrence(term, entry, text, *m.span(), doc)
                    shown = r.sense != SENSE_UNCERTAIN and r.evidence != "default"  # 'stable disease (SD)' is masked too, and is the term
                    out.append(r if shown else SenseReading(SENSE_OTHER, "wording", "another meaning"))
                continue
            # 'median DoR' (a name of mDoR) means whatever DoR means; the text may write DOR, names of several words are matched in any case
            inner = [(t, e, at) for t in term.built_on for e in t.abbrev_senses if (at := re.search(rf"(?<![A-Za-z0-9]){re.escape(e.abbr)}(?![A-Za-z0-9])", m.group()))]
            base = [_read_occurrence(t, e, text, m.start() + at.start(), m.start() + at.end(), doc) for t, e, at in inner]
            if told := next((r for r in base if r.sense == SENSE_OTHER and r.evidence == "definition"), None):
                out.append(told)
                continue
            out.append(_read_occurrence(term, entry, text, *m.span(), doc) if entry else
                       SenseReading(SENSE_OWN, "full name" if _FULL_NAME.search(form) else "default"))
    return tuple(out)


def term_readings(term: GlossaryTerm, text: str, doc_text: str | None = None) -> tuple[SenseReading, ...]:
    """What each mention of the term in this paragraph means; the paragraph alone is used when the document is not at hand."""
    if not term.abbrev_senses:
        return (SenseReading(SENSE_OWN, "default"),) if term.matches_source(text) else ()
    return _readings(term, text, doc_text if doc_text and text in doc_text else text if not doc_text else f"{text}\n\n{doc_text}")


def spelled_out_in(term: GlossaryTerm, text: str) -> int:
    """How often the paragraph writes the glossary's meaning in words: so many renderings of it have a source of their own,
    even if the abbreviation means something else."""
    still_open = {x for e in term.abbrev_senses for x in e.open_names}
    names = [n for n in (term.en, *term.en_aliases, *(x for e in term.abbrev_senses for x in e.own_names)) if _FULL_NAME.search(n) and n not in still_open]
    alternatives = "|".join(r"[-\s]+".join(map(re.escape, re.split(r"[-\s]+", n))) for n in sorted(names, key=len, reverse=True))
    return len(re.findall(alternatives, text, re.IGNORECASE)) if names else 0


def term_sense(term: GlossaryTerm, text: str, doc_text: str | None = None) -> str | None:
    """own when any mention has the glossary's meaning, other when none has and one is known to mean something else; None when
    the term is not in the paragraph."""
    senses = {r.sense for r in term_readings(term, text, doc_text)}
    return next((s for s in (SENSE_OWN, SENSE_OTHER, SENSE_UNCERTAIN) if s in senses), None)


def load_glossary(path: str | Path, derive: bool = True) -> list[GlossaryTerm]:
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    terms: list[GlossaryTerm] = []
    for item in raw.get("terms", []):
        terms.append(
            GlossaryTerm(
                id=str(item["id"]),
                en=str(item["en"]),
                en_aliases=tuple(item.get("en_aliases") or ()),
                zh_preferred=str(item["zh_preferred"]),
                zh_forbidden=tuple(item.get("zh_forbidden") or ()),
                companion_en=tuple(item.get("companion_en") or ()),
                domain=tuple(item.get("domain") or ()),
                source=str(item.get("source", "")),
                tier_level=str(item.get("tier_level") or TIER_A_GATE),
                exclude_context=tuple(item.get("exclude_context") or ()),
                zh_accepted=tuple(item.get("zh_accepted") or ()),
                abbrev_senses=_sense_entries(item.get("abbrev_senses")),
            )
        )
    terms = derive_companions(terms) if derive else terms
    return [_with_inner_terms(t, terms) for t in terms]


def match_terms_in_text(
    text: str,
    terms: list[GlossaryTerm],
    gate_only: bool = False,
) -> list[GlossaryTerm]:
    """Match glossary terms present in source text; set gate_only=True to filter to Tier A_GATE."""
    if gate_only:
        return [t for t in terms if t.is_gate_enforced and t.matches_source(text)]
    return [t for t in terms if t.matches_source(text)]


def select_prompt_terms(
    text: str,
    terms: list[GlossaryTerm],
    max_prompt_only: int | None = 12,
    skip_domains: tuple[str, ...] = ("trial_design",),
    doc_text: str | None = None,
) -> tuple[list[GlossaryTerm], list[GlossaryTerm]]:
    """Terms to inject into a translation prompt, as (gate_terms, prompt_only_terms).

    * Longest-span wins: a term whose every match lies inside a longer matched term's span is dropped
      (no 'trastuzumab -> 曲妥珠单抗' hint inside 'trastuzumab deruxtecan', no EGFR hint inside the
      HER2 long form, no 'ECOG' next to 'ECOG performance status').
    * All A_GATE terms are kept (they are what the gate will check).
    * B_PROMPT_ONLY terms skip generic trial-design vocabulary the model already knows and are capped.
    * An abbreviation that means something else in this document (doc_text) is left out; one whose meaning cannot be told
      comes back in the second list, marked `conditional`, after the capped reference terms.
    """
    matched = [(t, t.match_spans(text)) for t in terms]
    matched = [(t, spans) for t, spans in matched if spans]
    senses = {t.id: _prompt_sense(t, text, doc_text) for t, _ in matched if t.abbrev_senses}
    matched = [(t if senses.get(t.id) in (None, SENSE_OWN, SENSE_UNCERTAIN) else replace(t, en=senses[t.id]), spans)
               for t, spans in matched if senses.get(t.id) != SENSE_OTHER]

    def covered(spans: list[tuple[int, int]], by: list[tuple[int, int]]) -> bool:
        return all(any(bs <= s and e <= be and (be - bs) > (e - s) for bs, be in by) for s, e in spans)

    kept = []
    for t, spans in matched:
        longer = [sp for u, us in matched if u.id != t.id for sp in us]
        if not covered(spans, longer):
            kept.append((t, spans))
    open_ = [t for t, _ in kept if senses.get(t.id) == SENSE_UNCERTAIN]
    kept = [(t, spans) for t, spans in kept if senses.get(t.id) != SENSE_UNCERTAIN]
    gate = [t for t, _ in kept if t.is_gate_enforced]
    prompt_only = [t for t, _ in kept if not t.is_gate_enforced and not (set(t.domain) & set(skip_domains))]
    if max_prompt_only is not None:
        prompt_only = prompt_only[:max_prompt_only]
    return gate, prompt_only + [replace(t, conditional=True) for t in open_ if not set(t.domain) & set(skip_domains)]


def _prompt_sense(term: GlossaryTerm, text: str, doc_text: str | None) -> str | None:
    """SENSE_*, or, for a paragraph that uses the abbreviation in two meanings, the full name to lock instead of it ('hazard ratio',
    not 'HR'); without a full name in the paragraph the rendering is only conditional."""
    readings = term_readings(term, text, doc_text)
    senses = {r.sense for r in readings}
    if not {SENSE_OWN, SENSE_OTHER} <= senses:
        return term_sense(term, text, doc_text)
    if any(r.evidence == "full name" for r in readings):
        return next(n for n, p in zip((term.en, *term.en_aliases), term._patterns) if _FULL_NAME.search(n) and p.search(text))
    return SENSE_UNCERTAIN
