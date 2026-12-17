import json
import re
import unicodedata


CITATION_PATTERN = re.compile(
    r"\[(S\d+)\]"
)


MATH_TAG = re.compile(r"<math>([^<>\n]+)</math>")
MATH_SYMBOLS = {"×": r"\times ", "÷": r"\div ", "∈": r"\in ", "∉": r"\notin ", "∪": r"\cup ", "∩": r"\cap ", "≠": r"\ne ", "≤": r"\le ", "≥": r"\ge ", "∅": r"\varnothing ", "⊆": r"\subseteq ", "−": "-", "{": r"\{", "}": r"\}", "|": r"\mid "}


# Only recognize bounded symbolic expressions, never rewrite their values.
_INLINE_MATH = re.compile(r"\$\$[^$]+\$\$|\$[^$\n]+\$|\\\[.*?\\\]|\\\(.*?\\\)", re.S)
_ATOM = r"(?:n\([A-Z](?:\s*×\s*[A-Z])?\)|[A-Za-z](?![A-Za-z])|[-−]?\d+(?:\.\d+)?|∅|\{[^{}\n]{1,500}\}|\{\}|\([^()\n]{1,60}\))"
_EXPR = re.compile(r"(?<![\w])" + _ATOM + r"(?:\s*[=×÷∈∉∪∩≠≤≥⊆+*/−-]\s*" + _ATOM + r")+(?![\w])")
_REDUNDANT_CITATION = re.compile(r"\[\s*(S\d+)\s*\]|\(\s*(S\d+)\s*\)", re.I)


def format_math(answer):
    def convert(expression):
        expression = re.sub(r"\s+", " ", expression).strip()
        if not re.fullmatch(r"[A-Za-z0-9 .,+*/=(){}|:×÷∈∉∪∩≠≤≥∅⊆−-]+", expression):
            # Preserve unsupported notation as text, rather than inventing a conversion.
            return expression
        return "$" + "".join(MATH_SYMBOLS.get(c, c) for c in expression) + "$"
    # Preserve already delimited math; only convert recognized plain expressions.
    answer = MATH_TAG.sub(lambda m: convert(m.group(1)), answer)
    parts = []
    end = 0
    for match in _INLINE_MATH.finditer(answer):
        parts.append(_EXPR.sub(lambda m: convert(m.group()), answer[end:match.start()]))
        parts.append(match.group())
        end = match.end()
    parts.append(_EXPR.sub(lambda m: convert(m.group()), answer[end:]))
    return "".join(parts)


def parse_generated_answer(raw_answer):

    if not isinstance(raw_answer, str):
        raise ValueError("Expected text response")
    text = raw_answer.strip()

    if text.startswith("```"):

        text = re.sub(
            r"^```(?:json)?\s*",
            "",
            text,
        )

        text = re.sub(
            r"\s*```$",
            "",
            text,
        )

    try:

        result = json.loads(text)

    except json.JSONDecodeError as exc:

        raise ValueError(
            f"Invalid JSON at character {exc.pos}"
        ) from exc

    if not isinstance(result, dict):

        raise ValueError(
            "Expected JSON object"
        )

    if set(result) != {"status", "paragraphs"}:
        raise ValueError("Unexpected JSON fields")
    status = result["status"]
    paragraphs = result["paragraphs"]
    if status not in ("answered", "insufficient_evidence") or not isinstance(paragraphs, list):
        raise ValueError("Invalid structured answer")
    if status == "insufficient_evidence":
        if paragraphs:
            raise ValueError("Refusal must have empty paragraphs")
        return {"status": status, "answer": ""}
    if not paragraphs:
        raise ValueError("Answered response requires paragraphs")
    rendered = []
    for paragraph in paragraphs:
        if not isinstance(paragraph, dict) or set(paragraph) != {"text", "source_ids"}:
            raise ValueError("Invalid paragraph fields")
        text = paragraph["text"]
        ids = paragraph["source_ids"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Invalid paragraph text or inline citation")
        if not isinstance(ids, list) or not ids:
            raise ValueError("Missing paragraph source_ids")
        if any(not isinstance(i, str) or not re.fullmatch(r"S[1-9]\d*", i) for i in ids):
            raise ValueError("Invalid source ID")
        def strip_redundant(match):
            source_id = (match.group(1) or match.group(2)).upper()
            if source_id not in ids:
                raise ValueError("Inline citation conflicts with paragraph source_ids")
            return ""
        text = _REDUNDANT_CITATION.sub(strip_redundant, text).strip()
        if not text:
            raise ValueError("Empty paragraph after citation normalization")
        markers = " ".join(f"[{i}]" for i in dict.fromkeys(ids))
        rendered.append(format_math(text) + " " + markers)
    return {"status": status, "answer": "\n\n".join(rendered)}


def validate_citations(answer, sources):

    if not isinstance(answer, str) or not isinstance(sources, dict):
        return {"valid": False, "reason": "invalid_citation_input", "citations": []}
    citation_ids = list(
        dict.fromkeys(
            CITATION_PATTERN.findall(answer)
        )
    )

    if not citation_ids:

        return {
            "valid": False,
            "reason": "missing_citations",
            "citations": [],
        }

    unknown_ids = [
        source_id
        for source_id in citation_ids
        if source_id not in sources
    ]

    if unknown_ids:

        return {
            "valid": False,
            "reason": "unknown_citation_ids",
            "unknown_ids": unknown_ids,
            "citations": [],
        }

    citations = []

    for source_id in citation_ids:

        source = sources[source_id]

        if (
            not isinstance(source, dict)
            or type(source.get("accuracy_verified")) is not bool
            or not source.get("source")
            or type(source.get("pdf_page")) is not int
            or source["pdf_page"] <= 0
            or not source.get("chapter")
            or type(source.get("printed_page")) is not int
            or source["printed_page"] <= 0
        ):

            return {
                "valid": False,
                "reason": "invalid_citation_metadata",
                "citations": [],
            }

        citations.append(source)

    return {
        "valid": True,
        "reason": "citation_ids_valid",
        "citations": citations,
    }


# Conservative script/word checks, not a semantic language classifier.
TANGLISH_MARKERS = set("indha andha idhu adhu avan avanoda avanga yenna enna yen edhukku eppadi epdi irukku irundhuchu irundhadhu irundhaan bayandhaan bayama bayapattathu bayapattadhu parakka mudiyala mudiyum pannunga pannu pannalaam seyyalaam sollalaam aagum varum nu nala naala kooda mela keezha dhaan thaan oda ku la illai illa kidaikkum podhu kaaranam purinjukkalaam endraal endral enbadhu vendum vendiya kondu ovvoru serthu perukkal kanangal vidai kanakku paarunga".split())


# Romanized Tamil has no single spelling standard. Normalize vowel length
# and common dental consonant spellings before comparing lexical markers.
def _roman_key(word):
    word = re.sub(r"([aeiou])\1+", r"\1", word.lower())
    return word.replace("th", "t").replace("dh", "d")

_TANGLISH_KEYS = {_roman_key(w) for w in TANGLISH_MARKERS | set(
    "avanukku thanoda thanakku siragugal siragukal kadal kadalai "
    "bayam bayandhu bayanthaan bayandhan ninaithaan ninaichaan "
    "nambikkai nambala nambavillai thaanga thangadhu thaangathu "
    "thaangaadhu vizhundhuduven vizhundhu vizhuven uyaram uyarathil "
    "irundhu irundathu irundhathu irunthathu paarthu paathu "
    "enakku unakku namakku avar avargal athanala adhanala "
    "enbathaal enbadhaal enbathal enbadhal endru enru endrathu "
    "enbatharku solli sonnaan seithaan seidhaan seyyum seiyum "
    "koodathu koodaadhu mudiyathu mudiyaathu theriyum theriyala "
    "porul vilakkam badhil pathil romba migavum periya siriya "
    "thanathu thanadhu thanudaiya udaiya patri pathi keezhe mele "
    "irukkum irunthaan paranthaan parandhaan parakkavum parappatharku "
    "avanai avanukku avankitta avanoda avana avanu avangalukku "
    "bayapattan bayapattavan bayappattaan bayappattathu bayappattadhu "
    "bayapadaan bayandhuttan bayandhuttaan nenachaan nenachan nenaitthaan "
    "nenaichaan nenaichan nenaithaan nenaichathu nenaichadhu "
    "thanguma thaanguma thangathu thaangathu nambikkaiyilla "
    "irundhaan irundhan irunthan irundhuchu irunchu irundhathunaala "
    "paathaan paathan paarthaan paathadhunaala paathathunaala "
    "parandhu parandhupona parakkaama parakkala parakkave "
    "sonnaanga sonnanga sonnadhu sonnathu nadakkudhu nadakudhu "
    "kandupidikkalaam puriyum puriyala chedikku thanni thevai "
    "serndha serntha eduthu eduthuttu vechu vachuttu pidikka "
    "irundha iruntha irundhaal irunthaal rendu ellaa ellaam "
    "ovvoruthar ovvoru uruppu uruppugal kanam kanathoda "
    "ippadi apdi appadi ipdi idhuku ithuku adhuku athuku "
    "kaaranathunaala adhunaala athunaala adhukku ithukku".split())}
_TANGLISH_SUFFIX = re.compile(r"[a-z]{3,}(?:kkaaga|kkaga|ukku|udaiya|villai|mudiyala|pattathu|pattadhu|ndhaan|nthaan|ndhathu|nthathu|girathu|kirathu|kiraanga|ngaamal|vittathu)$")

def _tanglish_evidence(words):
    keys = {_roman_key(w) for w in words}
    lexical = keys & _TANGLISH_KEYS
    morphological = {_roman_key(w) for w in words if _TANGLISH_SUFFIX.fullmatch(w)}
    return len(lexical | morphological) >= 2 and bool(lexical)


def requires_math_steps(query, subject=None):
    if subject not in (None, "mathematics"):
        return False
    # Only obvious calculation requests; avoid forcing steps for definitions.
    return bool(re.search(r"\d", query) and re.search(
        r"[=×÷+−]|\b(?:calculate|solve|compute|find|evaluate)\b|காண்க|கணக்கிடு|கண்டறி|kandupidi", query, re.I))


def validate_answer_quality(answer, language, query, subject=None):
    def fail(reason):
        return {"valid": False, "reason": reason}

    if not isinstance(answer, str) or not answer.strip():
        return fail("empty_answer")
    if any(ord(c) < 32 and c not in "\n" for c in answer) or "\ufffd" in answer:
        return fail("invalid_control_character")
    if re.search(r"(?<![A-Za-z])(?:imes|rac|qrt)(?![A-Za-z])", answer):
        return fail("broken_math_command")
    if "<math>" in answer or "</math>" in answer:
        return fail("unbalanced_math_tags")
    if language == "tamil" and re.search(r"கை(?:கள்|களால்|களைக்|களை)\s*\([^)]*(?:விங்க்ஸ்|wings|சிறகு)", answer, re.I):
        return fail("translation_mismatch")
    prose = CITATION_PATTERN.sub("", answer)
    if not prose.strip():
        return fail("empty_answer")
    # Exclude math when checking the language of prose.
    prose = re.sub(r"\\\[.*?\\\]|\\\(.*?\\\)|\$\$.*?\$\$|\$[^$\n]+\$", " ", prose, flags=re.S)
    # Reject unrelated alphabetic scripts, even when the Tamil ratio passes.
    for char in prose:
        if char.isalpha() and not ("\u0b80" <= char <= "\u0bff" or
                                   unicodedata.name(char, "").startswith("LATIN ")):
            return fail("unexpected_script")
    if re.search(r"\\[A-Za-z]+", prose):
        return fail("unwrapped_latex")
    if answer.count("$") % 2:
        return fail("unbalanced_latex")
    if language == "tanglish" and re.search(r"\bseagull\b|\bkadal\s*paravai\b", query, re.I) and re.search(r"\bkadal\s*mee[nm]\b", prose, re.I):
        return fail("translation_mismatch")
    tamil = sum("\u0b80" <= c <= "\u0bff" and c.isalpha() for c in prose)
    latin = len(re.findall(r"[A-Za-z]", prose))
    words = set(re.findall(r"[a-z]+", prose.lower()))
    if language == "tanglish" and (any("\u0b80" <= c <= "\u0bff" for c in prose) or not _tanglish_evidence(words)):
        return fail("language_mismatch_tanglish")
    if language == "tamil" and subject == "mathematics":
        # Ignore bounded symbolic expressions and standalone variables only
        # for language scoring; keep the original answer and safety checks.
        math_prose = _EXPR.sub(lambda m: " " if re.fullmatch(
            r"[A-Za-z0-9 .,+*/=(){}|:×÷∈∉∪∩≠≤≥∅⊆−-]+", m.group()) else m.group(), prose)
        math_prose = re.sub(r"(?<![A-Za-z])(?:[A-Za-z])(?![A-Za-z])", " ", math_prose)
        math_prose = re.sub(r"(?im)^\s*(?:step\s*\d+|given(?: values)?|formula|working|result|answer)\s*:", " ", math_prose)
        latin = len(re.findall(r"[A-Za-z]", math_prose))
    if language == "tamil" and (tamil < 2 or tamil < latin * 0.25):
        return fail("language_mismatch_tamil")
    if language == "english" and (latin < 2 or tamil > latin):
        return fail("language_mismatch_english")
    if language == "tamil" and re.search(r"seagull|கடற்பறவை|கடற்காகம்", query, re.I) and re.search(r"கடல்\s*மீன்", prose):
        return fail("translation_mismatch")
    if language == "tanglish" and re.search(r"cartesian|\bsets?\b", query, re.I) and re.search(r"\bporulgal(?:in|ai|oda)?\b", prose, re.I):
        return fail("math_terminology_mismatch")
    # Layout is a preference, not proof of mathematical correctness.
    # Unsupported plain notation is retained instead of causing a 503.
    for opening, closing in ((r"\[", r"\]"), (r"\(", r"\)")):
        if answer.count(opening) != answer.count(closing):
            return fail("unbalanced_latex")
    return {"valid": True, "reason": "format_checks_passed"}
