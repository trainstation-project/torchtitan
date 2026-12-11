# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Prompt- and answer-side clean-up of an AIME-format math dataset.

    PYTHONPATH=<repo root> python clean_math.py <in dir> <out dir>

Input: a dataset produced by align_math.py (final answer ends in one
\\boxed{integer}). The format audit of 2026-12-06 found that the problem
statements still carry artefacts of their sources that an AIME statement never
has, and a few rows whose answer is not what the eval grader would accept.
This pass makes a row look like an eval request and its expected response:

  answer side (rows dropped)
    * the final answer contains a think tag;
    * the reasoning or the answer quotes the instructions of the source prompt
      ("Make sure to put the answer (and only answer) inside ...", "the user says ...");
    * the eval's own grader (post_train_eval/reasoning/benchmarks/aime.py) does not grade the
      final answer as correct against the dataset's reference answer, or the
      reference is not an integer for that grader.
  prompt side
    * dropped: statements that depend on an image or a link, show the answer
      (a boxed value, an "Answer:" line, a [hide] block), are fill-in-the-blank
      items, refer to a figure that is not there, carry a translation note or
      non-Latin text;
    * rewritten: leading task labels ("12.", "Example 5", "## Task B-1.3.",
      "Problem 4.", "[ topic tags ]", "B1.", "Four,") and point marks
      ("(5 points)") are removed, as are trailing "#" lines and
      "Proposed by" credits. Nothing else in the statement is touched.

The user message is rebuilt as "<statement>\\n<eval instruction>" exactly as
the eval's AIME benchmark does, and token counts are recomputed. Reasoning
and answer text are not changed. uuids are made unique. A held-out row whose
statement also occurs in train (after removing spacing and \\left/\\right) is
dropped from heldout.
"""
import glob
import json
import os
import re
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import align_math  # noqa: E402
import paths  # noqa: E402

ASSETS = paths.ASSETS
INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."
ROW_GROUP_SIZE = 500
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", 32768))

paths.use_eval()
from benchmarks import aime as math_grader  # noqa: E402  (the eval's AIME grader)

# ---- statements that are dropped
DROP = {
    "drop_image_or_link": re.compile(
        r"!\[|<img|\[img|https?://|\.(?:png|jpg|jpeg|gif)\b", re.I
    ),
    "drop_answer_shown": re.compile(
        r"\\boxed|\\fbox|\[/?hide|^\s*(?:\\section\*?\{)?\s*(?:answer|an[s]|solution|hint|proof|remark|note)\b\s*[.:\\]",
        re.I | re.M,
    ),
    "drop_fill_in_blank": re.compile(
        r"\\qquad|_{3,}|\\underline\{\s*(?:\\hspace|\\quad|~|\s)*[^}]*\}\s*[.?]?\s*$|\\square\s*[.$]"
    ),
    "drop_translation_note": re.compile(r"translat", re.I),
    "drop_non_latin": re.compile(
        r"[\u0400-\u04ff\u3000-\u9fff\uac00-\ud7af\uff00-\uffef]"
    ),
    "drop_missing_figure": re.compile(
        r"\b(?:figure|fig\.|diagram|picture|drawing|as shown)\b", re.I
    ),
    "drop_table_or_markup": re.compile(
        r"\|\s*:?-{3,}|\[list|\[\*\]|\[url|\[color|\[/?center\]|\\(?:plus|minus|equal)\{\}|see attached|attachment",
        re.I,
    ),
    # scraped olympiad archives ("30th BMO 1994 Problem 1 ...") lost their exponents and subscripts
    "drop_contest_scrape": re.compile(
        r"^\s*\d+(?:st|nd|rd|th)\s+[^\n]{0,40}?\b(?:19|20)\d\d\b[^\n]{0,30}?\bProblem\b"
    ),
    "drop_not_english": re.compile(
        r"(?:\b(?:der|das|und|is[t]|f\u00fcr|eine|sind|wird|dla|jest|liczba|les|une|dans|pour|los|las|una|para)\b.*){3}",
        re.I | re.S,
    ),
    "drop_answer_shown_at_end": re.compile(
        r"\b(?:answer|an[s])\b\s*[:.]?\s*\$?[-\d\\(][^\n]{0,80}$",
        re.I,
    ),
    "drop_worked_solution": re.compile(
        r"\b(?:we get|we obtain|therefore|thus|hence|so the answer)\b[^.?\n]{0,80}=\s*\$?\s*-?\d[^.?\n]{0,20}\.?\s*$",
        re.I,
    ),
    # a statement that stops in mid-sentence is a blank to fill in
    "drop_fill_in_blank_dangling": re.compile(
        r"(?:\b(?:is|are|equals|equal to|be|was|were|has|have|of|to|the|a|an|and|then)|[:,])\s*\$?\s*$",
        re.I,
    ),
}
# checked on the cleaned statement only (the label pass may already have removed them)
DROP_CLEANED = {
    "drop_latex_topic_label": re.compile(
        r"^\s*\$\s*(?:\\left)?\[|^\s*\$\\underline\{\\text"
    ),
    "drop_source_label": re.compile(r"^\s*[^\n.?$]{0,60}\bProblem\s+\d+\b"),
}
_asy = re.compile(r"\[asy\]")
# Instructions of the source prompts. A trace that repeats them refers to text that our prompt does not
# contain (our only instruction is INSTRUCTION), so the row is dropped.
ECHO = re.compile(
    r"\(and only answer\)|only answer inside|Solve the following math problem|put the answer inside|"
    r"output the final answer within|<answer>|</answer>|the user (?:says|said|asks|asked|wants|instruct)|"
    r"the instruction (?:says|said|is)|as an AI|the system prompt|Your task is to solve a given problem|"
    r"You will be given a problem|Return your final response",
    re.I,
)
_concluding = re.compile(
    r"\b(?:therefore|thus|hence|we get|we obtain)\b([^?]{0,150})$", re.I
)

# ---- leading labels that are removed (applied repeatedly)
_ORD = "One|Two|Three|Four|Five|Six|Seven|Eight|Nine|Ten|Eleven|Twelve"
_KIND = "Problem|Task|Exercise|Example|Question|Subject|Variant|Aufgabe|Zadatak"
LEAD = [
    re.compile(r"#+[^\n]*\n+"),  # markdown header line
    re.compile(r"\\section\*?\{[^}\n]*\}\s*"),  # \section*{Problem 3 - 011043}
    re.compile(r"\[[^\]\n]{4,150}\]\s*(?=\n|\[)"),  # [ topic tag ] on its own line
    re.compile(
        r"\[[^=\n]{4,200}\]\$?[ \t]*\n\s*\n"
    ),  # a first paragraph made of [ tags ]
    re.compile(r"\[\d+\]\s+"),  # [4] point value
    re.compile(r"\d+(?:,\s*\d+)+\s*\n+"),  # 8,9 (grade labels) on their own line
    re.compile(r"\(solved by[^)\n]*\)\.?\s*", re.I),
    re.compile(
        r"\([^()\n]{0,80}\b(?:19|20)\d\d\b[^()\n]{0,80}\)\s*"
    ),  # (2007 Croatian Mathematical Competition)
    re.compile(
        r"\d+(?:[.-]\d+)*\s*\*{0,2}\.?\s+\*{0,2}\s*(?=[A-Z][a-z]*[\s,])"
    ),  # 44 Let  1.23 In  3.1.5 * For
    re.compile(r"\d+(?:\(\d+\)|[A-Za-z]|\*)\.\s+"),  # 19(1260).  1A.  126*.
    re.compile(r"[.,]\s+"),  # stray leading punctuation
    re.compile(r"\$\d+\s*\\cdot\s*\d+\$\s+(?=[A-Z])"),  # $4 \cdot 70$ The sequence ...
    re.compile(r"Authors?:[^\n]*\n+"),
    re.compile(r"\[(?:%s)[^\]\n]{0,40}\]\s*" % _KIND),  # [Example 3.4.6]
    re.compile(
        r"(?:%s)\s+[A-Z]{0,2}-?\d+(?:[./-]\d+)*[.:]?\s+" % _KIND
    ),  # Problem 4. / Example 4.37.
    re.compile(r"\(?\d+(?:\.\d+)*[.)]\s+"),  # 12.  10.1.  (3)
    re.compile(r"[A-Z]{1,2}-?\d+(?:\.\d+)+[.:]?\s+"),  # I3.2  G4.3.
    re.compile(r"[A-Z]{1,2}-?\d+[.:]\s+"),  # B1.  C2:
    re.compile(r"(?:%s)[,.]\s*" % _ORD),  # Four, (15 points) ...
    re.compile(r"[IVX]{1,4}\.\s+"),  # II. (25 points)
    re.compile(r"[(\[]\s*\d+\s*(?:points?|marks?|pts)\s*[)\]]\s*", re.I),  # (5 points)
    re.compile(r"\*{1,2}\s+"),  # stray emphasis marks
]
_points = re.compile(r"[ \t]*[(\[]\s*\d+\s*(?:points?|marks?|pts)\s*[)\]]", re.I)
_trail = [
    re.compile(r"\s*#+\s*$"),
    re.compile(
        r"\n\s*[^\n$]*\b(?:19|20)\d\d\b[^\n$]*(?:Round|Olympiad|Competition|Contest|Bonanza|Exam|#\d)[^\n$]*$"
    ),
    re.compile(r"\n\s*\(?(?:[A-Z]\.\s?){1,2}[A-Z][a-z]+\)?\.?\s*$"),  # (S. Berlov)
    re.compile(r"\n\s*Prof\.[^\n]*$"),
    re.compile(r"\n[^\n]*Proposed by[^\n]*$"),
    re.compile(
        r"\s*\([^()\n]{0,80}\b(?:19|20)\d\d\b[^()\n]{0,80}\)\s*$"
    ),  # (2007, Korean Mathematical Olympiad)
    re.compile(r"\s*\[i\]\s*Proposed by[^\[]*\[/i\]\s*$", re.I),
    re.compile(r"\s*\(?\s*Proposed by [^\n()]{0,80}\)?\s*$"),
]
# what a cleaned statement must not start with any more
RESIDUAL = re.compile(
    r"\s*(?:[#.,*|]|[A-Z]{1,3}\.\s*\d|\\section|\(?\d+(?:\.\d+)*[.)*:]|\d+(?:\.\d+)+\s+[A-Z$\\]|\d+[A-Z]|\d+(?:st|nd|rd|th)\s+[A-Z]"
    r"|\[\d+\]|\(\d+\)|(?:%s)\s+[A-Z]?-?\d|\[[^\]\n]{4,150}\]\s*\n)" % _KIND
)
_bbcode = re.compile(r"\[/?[ibu]\]")
_math = re.compile(
    r"\$\$.*?\$\$|\$[^$]*\$|\\\[.*?\\\]|\\\(.*?\\\)|\\[A-Za-z]+", re.S
)  # formulas and commands
_word = re.compile(r"[A-Za-z]{3,}")
_task = re.compile(
    r"find|calculate|compute|determine|evaluate|solve|what|how|simplify|=\s*\$?\s*$",
    re.I,
)
# ... and what it must start with: a sentence, a formula, or a count ("33 friends ...")
START_OK = re.compile(
    r"(?:[A-Z][A-Za-z\u00c0-\u017e'\u2019-]*\.?[\s,:]|\$|\\\(|\\\[|\d[\d,]* [a-z]{2,})"
)


def clean_statement(p):
    """(cleaned statement, changed?)"""
    s = p.strip()
    while True:
        for pat in LEAD:
            m = pat.match(s)
            if m and len(s) - m.end() >= 20:
                s = s[m.end() :].lstrip()
                break
        else:
            break
    s = _points.sub("", s)
    s = _bbcode.sub("", s)
    prev = None
    while prev != s:
        prev = s
        for pat in _trail:
            s = pat.sub("", s).rstrip()
    s = s.strip()
    if s and s != p.strip() and s[0].islower() and re.match(r"[a-z]{2,}\b", s):
        s = s[0].upper() + s[1:]
    return s, s != p


def norm(p):
    return re.sub(r"\\left|\\right|[\s$]|\\[,;!: ]", "", p).lower()


_tok = None


def process(path):
    global _tok
    if _tok is None:
        from torchtitan.experiments.transformers_modeling_backend.tokenizer import (
            HFBackendTokenizer,
        )

        _tok = HFBackendTokenizer(tokenizer_path=ASSETS)
    counts, kept = {}, []

    def count(key):
        counts[key] = counts.get(key, 0) + 1

    for r in pq.read_table(path).to_pylist():
        count("rows_in")
        user, asst = r["messages"]
        answer, reference = asst["content"], str(r["expected_answer"])
        if (
            "<think>" in answer
            or "</think>" in answer
            or "<think>" in asst["reasoning_content"]
            or "</think>" in asst["reasoning_content"]
        ):
            count("drop_think_tag_in_target")
            continue
        if ECHO.search(asst["reasoning_content"]) or ECHO.search(answer):
            count("drop_quotes_source_prompt")
            continue
        if os.environ.get("ALIGN_MODE") == "nonint":
            # Non-integer references: the eval grader does not apply; the boxed answer must equal the reference.
            if math_grader.normalize_integer(
                reference
            ) is not None or not align_math.aligned_nonint(r):
                count("drop_answer_differs_from_reference")
                continue
        else:
            good, _ = math_grader.is_correct(answer, reference)
            if not good or math_grader.normalize_integer(reference) is None:
                count("drop_grader_rejects")
                continue
        problem = r["problem"]
        reason = next(
            (
                k
                for k, pat in DROP.items()
                if pat.search(problem)
                and not (k == "drop_missing_figure" and _asy.search(problem))
            ),
            None,
        )
        if reason:
            count(reason)
            continue
        statement, changed = clean_statement(problem)
        reason = next(
            (
                k
                for k, pat in DROP.items()
                if pat.search(statement)
                and not (k == "drop_missing_figure" and _asy.search(statement))
            ),
            None,
        )
        if reason:
            count(reason)
            continue
        if (
            RESIDUAL.match(statement)
            or not START_OK.match(statement)
            or len(statement) < 20
        ):
            count("drop_label_not_removed")
            continue
        ref_digits = re.sub(r"\\mathrm\{[^}]*\}|[^0-9-]", "", reference)
        if ref_digits and re.search(
            r"\b(?:answer|an[s])\b\W{0,6}\$?\\?\(?\s*"
            + re.escape(ref_digits)
            + r"(?!\d)",
            statement,
            re.I,
        ):
            count("drop_answer_shown")
            continue
        if (len(statement) < 40 and not _task.search(statement)) or not _word.search(
            _math.sub(" ", statement)
        ):
            count("drop_no_task")
            continue
        reason = next(
            (k for k, pat in DROP_CLEANED.items() if pat.search(statement)), None
        )
        if reason:
            count(reason)
            continue
        m = _concluding.search(statement)
        if m and not _task.search(m.group(1)):
            count("drop_worked_solution")
            continue
        if changed:
            count("statement_rewritten")
        r["problem"] = statement
        r["expected_answer"] = reference
        r["messages"] = [
            {
                "role": "user",
                "content": f"{statement}\n{INSTRUCTION}",
                "reasoning_content": "",
            },
            asst,
        ]
        text = _tok.apply_chat_template(r["messages"]).rstrip("\n")
        r["n_tokens"] = len(_tok.encode(text, add_bos=True, add_eos=False))
        if r["n_tokens"] > MAX_TOKENS:
            count("drop_too_long")
            continue
        kept.append(r)
    return os.path.basename(path), counts, kept


def main():
    src, out = sys.argv[1].rstrip("/"), sys.argv[2].rstrip("/")
    assert os.path.abspath(src) != os.path.abspath(out)
    files = sorted(glob.glob(f"{src}/train-*.parquet")) + [f"{src}/heldout.parquet"]
    parts = {}
    stats = {"source": src, "train": {"counts": {}}, "heldout": {"counts": {}}}
    with ProcessPoolExecutor(len(files)) as ex:
        for name, counts, kept in ex.map(process, files):
            parts[name] = kept
            a = stats["heldout" if name.startswith("heldout") else "train"]["counts"]
            for k, v in counts.items():
                a[k] = a.get(k, 0) + v
    # unique uuids: the source uuid is "NaN" for some rows and repeats across source splits
    seen = {}
    for name in sorted(parts):
        for r in parts[name]:
            base = r["uuid"]
            if base.startswith("NaN"):
                base = (
                    f"{zlib.crc32(r['problem'].encode()):08x}-{base.rsplit('-', 1)[-1]}"
                )
            n = seen.get(base, 0)
            seen[base] = n + 1
            r["uuid"] = base if n == 0 else f"{base}#{n}"
    train_norm = {
        norm(r["problem"])
        for name, rows in parts.items()
        if name != "heldout.parquet"
        for r in rows
    }
    before = len(parts["heldout.parquet"])
    parts["heldout.parquet"] = [
        r for r in parts["heldout.parquet"] if norm(r["problem"]) not in train_norm
    ]
    stats["heldout"]["counts"]["drop_statement_in_train"] = before - len(
        parts["heldout.parquet"]
    )
    os.makedirs(out, exist_ok=True)
    for old in glob.glob(f"{out}/*.parquet"):
        os.remove(old)
    for name, rows in parts.items():
        a = stats["heldout" if name.startswith("heldout") else "train"]
        a["rows"] = a.get("rows", 0) + len(rows)
        a["tokens"] = a.get("tokens", 0) + sum(r["n_tokens"] for r in rows)
        pq.write_table(
            pa.Table.from_pylist(rows), f"{out}/{name}", row_group_size=ROW_GROUP_SIZE
        )
    with open(f"{out}/stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
