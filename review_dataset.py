
import json
import base64
import html
from pathlib import Path

import pymupdf


BASE_DIR = Path(__file__).resolve().parent

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

INPUT_PATH = PROCESSED_DIR / "all_cleaned_pages.json"
OUTPUT_PATH = PROCESSED_DIR / "dataset_review.html"


def main():

    records = json.loads(
        INPUT_PATH.read_text(encoding="utf-8")
    )

    review_records = []

    for record in records:

        pdf_path = RAW_DIR / record["source"]

        with pymupdf.open(pdf_path) as document:

            page = document[record["pdf_page"] - 1]

            pixmap = page.get_pixmap(
                matrix=pymupdf.Matrix(1.7, 1.7),
                alpha=False,
            )

            image = base64.b64encode(
                pixmap.tobytes("png")
            ).decode("ascii")

        review_records.append({
            "source": record["source"],
            "subject": record["subject"],
            "pdf_page": record["pdf_page"],
            "text": record["text"],
            "native_text": record.get("native_text") or "",
            "ocr_text": record.get("ocr_text") or "",
            "image": image,
        })

        print(
            f"Prepared: {record['subject']} "
            f"page {record['pdf_page']}"
        )

    data = json.dumps(
        review_records,
        ensure_ascii=False,
    ).replace("<", "\\u003c")

    template = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Curriculum RAG - Dataset Review</title>

<style>
* { box-sizing: border-box; }

body {
    margin: 0;
    font-family: "Segoe UI", "Nirmala UI", sans-serif;
    background: #111827;
    color: #e5e7eb;
}

header {
    padding: 20px 28px;
    background: #1f2937;
    border-bottom: 1px solid #374151;
}

h2 { margin: 0 0 10px; }

.toolbar {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
    padding: 15px 24px;
}

button, select, input, textarea {
    font: inherit;
    color: #e5e7eb;
    background: #1f2937;
    border: 1px solid #4b5563;
    border-radius: 7px;
    padding: 10px;
}

button { cursor: pointer; }

button:hover { background: #374151; }

.primary {
    background: #2563eb;
    border-color: #2563eb;
}

.container {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 18px;
    padding: 0 24px 24px;
}

.panel {
    background: #1f2937;
    padding: 16px;
    border-radius: 12px;
    min-width: 0;
}

.panel img {
    width: 100%;
    background: white;
}

textarea {
    width: 100%;
    min-height: 550px;
    line-height: 1.7;
    resize: vertical;
}

.metadata {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    margin-bottom: 15px;
}

label {
    display: block;
    margin-bottom: 5px;
    font-size: 13px;
    color: #9ca3af;
}

.metadata input,
.metadata select {
    width: 100%;
}

#status {
    color: #93c5fd;
    font-weight: 600;
}

@media(max-width: 900px) {
    .container {
        grid-template-columns: 1fr;
    }
}
</style>
</head>

<body>

<header>
    <h2>Curriculum RAG — Source Verification</h2>
    <div id="status"></div>
</header>

<div class="toolbar">
    <button onclick="navigate(-1)">Previous</button>
    <select id="pageSelect" onchange="jumpPage()"></select>
    <button onclick="navigate(1)">Next</button>
    <button onclick="loadCandidate('native_text')">
        Native candidate
    </button>
    <button onclick="loadCandidate('ocr_text')">
        OCR candidate
    </button>
    <button onclick="savePage(false)">Save draft</button>
    <button class="primary" onclick="savePage(true)">
        Verify page
    </button>
    <button onclick="exportReview()">Export JSON</button>
</div>

<div class="container">

    <div class="panel">
        <h3>Original PDF Page</h3>
        <img id="pageImage">
    </div>

    <div class="panel">
        <h3>Extracted Text & Metadata</h3>

        <div class="metadata">

            <div>
                <label>Printed textbook page</label>
                <input id="printedPage" type="number" min="1">
            </div>

            <div>
                <label>Chapter / Unit</label>
                <input id="chapter">
            </div>

            <div>
                <label>Section</label>
                <input id="section">
            </div>

            <div>
                <label>Page content type</label>
                <select id="contentType">
                    <option value="">Select type</option>
                    <option value="prose">Prose</option>
                    <option value="poem">Poem</option>
                    <option value="theory">Theory</option>
                    <option value="worked_example">
                        Worked example
                    </option>
                    <option value="exercise">Exercise</option>
                    <option value="grammar">Grammar</option>
                    <option value="mixed">Mixed content</option>
                    <option value="other">Other</option>
                </select>
            </div>

        </div>

        <textarea id="text"></textarea>

    </div>

</div>

<script>

const pages = __DATA__;

let index = 0;
let reviews = {};

const storageKey = "curriculum-rag-review-v1";

try {
    reviews = JSON.parse(
        localStorage.getItem(storageKey) || "{}"
    );
} catch (error) {
    reviews = {};
}

function key(page) {
    return page.source + ":" + page.pdf_page;
}

function element(id) {
    return document.getElementById(id);
}

pages.forEach((page, i) => {

    const option = document.createElement("option");

    option.value = i;

    option.textContent =
        page.subject.toUpperCase() +
        " - PDF page " +
        page.pdf_page;

    element("pageSelect").appendChild(option);

});

function showPage() {

    const page = pages[index];

    const review = reviews[key(page)] || {};

    element("pageSelect").value = index;

    element("pageImage").src =
        "data:image/png;base64," + page.image;

    element("text").value =
        review.text ?? page.text;

    element("printedPage").value =
        review.printed_page ?? "";

    element("chapter").value =
        review.chapter ?? "";

    element("section").value =
        review.section ?? "";

    element("contentType").value =
        review.content_type ?? "";

    updateStatus();
}

function updateStatus() {

    const verified = pages.filter(
        page => reviews[key(page)]?.verified === true
    ).length;

    const current = reviews[key(pages[index])];

    element("status").textContent =
        "Page " + (index + 1) +
        " / " + pages.length +
        " | Verified: " + verified +
        " | Current: " +
        (current?.verified ? "Verified" : "Pending");
}

function savePage(verified) {

    const page = pages[index];

    const text = element("text").value.trim();

    const printedPage = Number(
        element("printedPage").value
    );

    const chapter = element("chapter").value.trim();

    const section = element("section").value.trim();

    const contentType = element("contentType").value;

    if (verified && (
        !text ||
        !Number.isInteger(printedPage) ||
        printedPage < 1 ||
        !chapter ||
        !contentType
    )) {
        alert("Complete the text and required metadata.");
        return false;
    }

    if (verified && !confirm(
        "Have you checked the text, reading order, " +
        "spelling, formulas and page number against " +
        "the original PDF?"
    )) {
        return false;
    }

    reviews[key(page)] = {
        source: page.source,
        subject: page.subject,
        pdf_page: page.pdf_page,
        printed_page: printedPage || null,
        chapter: chapter,
        section: section,
        content_type: contentType,
        text: text,
        verified: verified
    };

    try {
        localStorage.setItem(
            storageKey,
            JSON.stringify(reviews)
        );
    } catch (error) {
        alert(
            "Browser storage unavailable. " +
            "Export JSON before closing."
        );
    }

    updateStatus();

    return true;
}

function hasChanges() {

    const page = pages[index];

    const saved = reviews[key(page)] || {};

    return (
        element("text").value !==
            (saved.text ?? page.text) ||
        element("printedPage").value !==
            String(saved.printed_page ?? "") ||
        element("chapter").value !==
            (saved.chapter ?? "") ||
        element("section").value !==
            (saved.section ?? "") ||
        element("contentType").value !==
            (saved.content_type ?? "")
    );
}

function canLeave() {

    if (!hasChanges()) {
        return true;
    }

    return confirm("Discard unsaved changes?");
}

function navigate(direction) {

    const next = index + direction;

    if (next < 0 || next >= pages.length) {
        return;
    }

    if (!canLeave()) {
        return;
    }

    index = next;

    showPage();
}

function jumpPage() {

    const next = Number(element("pageSelect").value);

    if (!canLeave()) {
        element("pageSelect").value = index;
        return;
    }

    index = next;

    showPage();
}

function loadCandidate(type) {

    const candidate = pages[index][type];

    if (!candidate) {
        alert("Candidate unavailable.");
        return;
    }

    if (confirm("Replace current editor text?")) {
        element("text").value = candidate;
    }
}

function exportReview() {

    const blob = new Blob(
        [JSON.stringify(
            Object.values(reviews),
            null,
            2
        )],
        {type: "application/json"}
    );

    const url = URL.createObjectURL(blob);

    const link = document.createElement("a");

    link.href = url;
    link.download = "reviewed_pages.json";

    link.click();

    URL.revokeObjectURL(url);
}

showPage();

</script>
</body>
</html>
"""

    OUTPUT_PATH.write_text(
        template.replace("__DATA__", data),
        encoding="utf-8",
    )

    print("\nReview pages:", len(review_records))
    print("Review tool:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
