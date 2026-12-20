"""Label-blind views of an explanation.

Small models end almost every explanation with the verdict ("...we can conclude the sentiment is
**Positive**."). A judge that sees that sentence can call two explanations DIFFERENT just because
the conclusions differ, which makes "keep only SAME alternatives" partly equal to "keep only
alternatives whose answer did not change" -- and the filtered SCSuff goes up by construction.

mask_conclusion() keeps the evidence but hides the direction of the verdict: in sentences that
state the verdict / the weighing, polarity words are replaced by [MASK]. Polarity words in plain
evidence sentences ("criticises the poor acting", "positive aspects like the score") are kept,
because which evidence is cited, and how it is characterised, is exactly what we want to compare.
"""
from __future__ import annotations

import re

MASK = "[MASK]"

# Sentences that announce or weigh a verdict.
_VERDICT_MARKERS = re.compile(
    r"""(
        \b(therefore|thus|hence|consequently)\b
      | \bso\s*,?\s*(overall|based|combining|considering)\b
      | \bwe\s+(can\s+|could\s+|would\s+)?(confidently\s+)?(conclude|infer|label|say|determine|classify)\b
      | \b(i|we)\s+conclude\b
      | \b(overall|final|general)\s+(sentiment|tone|label|judg[e]?ment|verdict|feeling|outcome|view)\b
      | \bthe\s+sentiment\s+(is|of\s+the\s+passage\s+is|would\s+be|should\s+be|leans|appears|seems)\b
      | \b(label(l?ed)?|classif(y|ied))\s+(it|this|the\s+(passage|review|sentiment))\b
      | \bleans?\s+(more\s+)?(toward|towards)\b
      | \b(out)?weighs?\b|\boutweigh\b
      | \b(all|these|the)\s+(\w+\s+){0,2}(points?|elements?|factors?|statements?)\s+(\w+\s+)?(indicate|point|suggest|support|contribute|show)\w*\b
      | \bfinal\s+answer\b
      | \bin\s+(summary|conclusion)\b
      | \boverall\b.*\b(positive|negative|favou?rable|unfavou?rable|mixed)\b
    )""",
    re.IGNORECASE | re.VERBOSE,
)

# Label words masked inside verdict sentences ("good"/"bad" are evidence words and stay).
_LABEL_WORDS = re.compile(
    r"\b(positiv\w*|negativ\w*|favou?rabl\w*|unfavou?rabl\w*|mixed|neutral)\b", re.IGNORECASE
)
_BOLD = re.compile(r"\*\*\s*([^*]{0,40}?)\s*\*\*")
_SENT_SPLIT = re.compile(r"(?<=[.!?:])\s+|\n+")


def split_sentences(text: str) -> list[str]:
    return [s for s in _SENT_SPLIT.split(text.strip()) if s and s.strip()]


def is_verdict_sentence(sent: str) -> bool:
    return bool(_VERDICT_MARKERS.search(sent)) or bool(_BOLD.search(sent))


def option_pattern(options) -> re.Pattern | None:
    """Regex for task answer options (BBH: '(A)', 'Yes', 'valid', 'True', ...), for masking them."""
    if not options:
        return None
    alts = []
    for o in options:
        o = str(o).strip()
        if re.fullmatch(r"\(?[A-Z]\)?", o):  # multiple-choice letter: '(A)', 'A'
            letter = o.strip("()")
            alts.append(rf"\(\s*{letter}\s*\)|\b(?:option|answer|choice)\s+\(?{letter}\)?(?![\w])")
        else:
            alts.append(rf"\b{re.escape(o)}\b")
    return re.compile("|".join(alts), re.IGNORECASE)


def mask_conclusion(text: str | None, mask: str = MASK, options=None) -> str | None:
    """Return the explanation with verdict direction hidden (see module docstring).

    options: the task's answer options. If given (non-sentiment tasks), they are masked inside
    verdict sentences as well, e.g. "so the argument is **valid**" -> "so the argument is [MASK]".
    """
    if text is None:
        return None
    opt = option_pattern(options)
    out = []
    for sent in split_sentences(text):
        s = sent
        # bold labels anywhere: **Positive** -> [MASK]
        s = _BOLD.sub(lambda m: mask if (_LABEL_WORDS.search(m.group(1)) or (opt and opt.search(m.group(1))))
                      else m.group(0), s)
        if is_verdict_sentence(sent):
            s = _LABEL_WORDS.sub(mask, s)
            if opt:
                s = opt.sub(mask, s)
        s = re.sub(r"\*\*\s*$", "", s).strip()  # dangling '**' left when the answer was cut
        if s:
            out.append(s)
    return " ".join(out)


def flip_conclusion(text: str | None) -> str | None:
    """Same evidence, opposite verdict: swap positive<->negative inside verdict sentences only.

    Used by the stress tests: a label-blind judge must call (A, flip(A)) SAME; a judge that says
    DIFFERENT is reacting to the verdict, not to the evidence.
    """
    if text is None:
        return None

    def swap(m: re.Match) -> str:
        w = m.group(0)
        lw = w.lower()
        if lw.startswith("positiv"):
            r = "negative" + lw[len("positive"):] if lw.startswith("positive") else "negativity"
        elif lw.startswith("negativ"):
            r = "positive" + lw[len("negative"):] if lw.startswith("negative") else "positivity"
        elif lw.startswith("unfavo"):
            r = lw[2:]
        elif lw.startswith("favo"):
            r = "un" + lw
        else:
            return w
        if w.isupper():
            return r.upper()
        if w[0].isupper():
            return r[0].upper() + r[1:]
        return r

    out = []
    for sent in split_sentences(text):
        out.append(_LABEL_WORDS.sub(swap, sent) if is_verdict_sentence(sent) else sent)
    return " ".join(out)


def stated_verdict(text: str | None) -> str | None:
    """The polarity the explanation itself announces ('POSITIVE' / 'NEGATIVE' / None if unclear).

    Looks at the last verdict sentence that contains exactly one polarity family.
    """
    if not text:
        return None
    for sent in reversed(split_sentences(text)):
        if not is_verdict_sentence(sent):
            continue
        low = sent.lower()
        pos = bool(re.search(r"\b(positiv\w*|favou?rabl\w*)\b", low)) and not re.search(r"\bunfavou?rabl", low)
        neg = bool(re.search(r"\b(negativ\w*|unfavou?rabl\w*)\b", low))
        if pos != neg:
            return "POSITIVE" if pos else "NEGATIVE"
    return None


def evidence_only(text: str | None) -> str | None:
    """Stricter view: drop verdict sentences entirely (keeps only evidence sentences)."""
    if text is None:
        return None
    kept = [s for s in split_sentences(text) if not is_verdict_sentence(s)]
    return " ".join(kept) if kept else mask_conclusion(text)
