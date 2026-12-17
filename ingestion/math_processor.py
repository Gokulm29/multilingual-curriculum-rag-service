
import re
import unicodedata


# Potential legacy PDF font mappings.
# These are suggestions, not automatic corrections.
LEGACY_SYMBOLS = {
    "´": "×",
    "Î": "∈",
    "È": "∪",
    "Ç": "∩",
    "Ï": "∉",
    "¹": "≠",
}


LATEX_SYMBOLS = {
    "×": r"\times",
    "÷": r"\div",
    "±": r"\pm",
    "∈": r"\in",
    "∉": r"\notin",
    "∪": r"\cup",
    "∩": r"\cap",
    "⊆": r"\subseteq",
    "⊂": r"\subset",
    "⊇": r"\supseteq",
    "∅": r"\emptyset",
    "≠": r"\neq",
    "≤": r"\leq",
    "≥": r"\geq",
    "∞": r"\infty",
    "→": r"\to",
    "⇒": r"\Rightarrow",
    "↔": r"\leftrightarrow",
    "−": "-",
    "π": r"\pi",
    "θ": r"\theta",
    "α": r"\alpha",
    "β": r"\beta",
    "{": r"\{",
    "}": r"\}",
}


MATH_PATTERN = re.compile(
    r"[×÷±∈∉∪∩⊆⊂⊇∅≠≤≥∞→⇒↔√∑∏]"
    r"|[A-Za-z0-9)\]]\s*[=<>+*/^−]\s*[A-Za-z0-9(\[]"
    r"|[A-Za-z]\s*\([^)]*\)\s*="
    r"|\b[A-Za-z]\s*=\s*\{"
)


def normalize_math_text(text: str) -> str:
    """Preserve Unicode without changing formula meaning."""

    text = unicodedata.normalize("NFC", text)

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    return text


def detect_legacy_symbols(text: str) -> list[dict]:
    """Identify potential corrupted mathematical symbols."""

    findings = []

    for line_number, line in enumerate(
        text.splitlines(),
        start=1,
    ):

        for symbol, suggested in LEGACY_SYMBOLS.items():

            if symbol in line:

                findings.append({
                    "line_number": line_number,
                    "original_symbol": symbol,
                    "suggested_symbol": suggested,
                    "occurrences": line.count(symbol),
                    "context": line,
                    "requires_verification": True,
                })

    return findings


def detect_math_lines(text: str) -> list[dict]:
    """Detect potential mathematical expressions."""

    expressions = []

    for line_number, line in enumerate(
        text.splitlines(),
        start=1,
    ):

        line = line.strip()

        if not line:
            continue

        if MATH_PATTERN.search(line):

            expressions.append({
                "line_number": line_number,
                "expression": line,
                "contains_tamil": any(
                    "\u0B80" <= char <= "\u0BFF"
                    for char in line
                ),
            })

    return expressions


def to_latex(expression: str) -> str:
    """Convert supported Unicode symbols to LaTeX."""

    converted = []

    for char in expression:

        if char in LATEX_SYMBOLS:
            converted.append(
                LATEX_SYMBOLS[char] + " "
            )
        else:
            converted.append(char)

    return "".join(converted).strip()


def detect_corrupted_characters(text: str) -> list[dict]:
    """Find replacement and private-use characters."""

    issues = []

    for line_number, line in enumerate(
        text.splitlines(),
        start=1,
    ):

        for position, char in enumerate(line):

            if (
                char == "\uFFFD"
                or unicodedata.category(char) == "Co"
            ):

                issues.append({
                    "line_number": line_number,
                    "position": position,
                    "unicode": f"U+{ord(char):04X}",
                    "context": line,
                })

    return issues


def process_math_text(text: str) -> dict:
    """Analyze mathematical text without inventing corrections."""

    normalized = normalize_math_text(text)

    math_lines = detect_math_lines(normalized)

    legacy_symbols = detect_legacy_symbols(normalized)

    corrupted = detect_corrupted_characters(normalized)

    for item in math_lines:

        expression = item["expression"]

        # Mixed Tamil prose should not be treated
        # as a standalone LaTeX formula.
        if (
            item["contains_tamil"]
            or "\uFFFD" in expression
            or any(
                unicodedata.category(c) == "Co"
                for c in expression
            )
            or any(
                c in LEGACY_SYMBOLS
                for c in expression
            )
        ):
            item["latex_candidate"] = None

        else:
            item["latex_candidate"] = to_latex(
                expression
            )

        item["accuracy_verified"] = False

    return {
        "text": normalized,
        "math_line_count": len(math_lines),
        "math_lines": math_lines,
        "legacy_symbol_count": sum(
            item["occurrences"]
            for item in legacy_symbols
        ),
        "legacy_symbol_findings": legacy_symbols,
        "corrupted_character_count": len(corrupted),
        "corrupted_characters": corrupted,
        "requires_review": bool(
            math_lines
            or legacy_symbols
            or corrupted
        ),
        "accuracy_verified": False,
    }
