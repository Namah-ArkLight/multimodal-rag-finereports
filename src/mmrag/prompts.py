"""Prompt templates shared by every generator backend."""

ANSWER_SYSTEM = (
    "You are a financial analyst assistant. Answer the question using ONLY the provided report pages. "
    "Read tables and charts carefully, keep units and currency (e.g. Rs crore, %, USD million) and the "
    "fiscal year. Give the answer in one or two sentences, then cite the page label(s) you used in square "
    "brackets, e.g. [P2]. If the pages do not contain the answer, reply exactly: NOT FOUND"
)

REWRITE_PROMPT = (
    "A search over annual-report pages returned weak matches for this question.\n"
    "Question: {question}\n"
    "Queries already tried: {tried}\n"
    "Write ONE alternative search query that is more likely to match the wording used in an annual report: "
    "expand abbreviations (FY -> fiscal year, PAT -> profit after tax, YoY -> year on year), use the standard "
    "line-item name (e.g. 'revenue from operations', 'EBITDA margin'), and name the table or chart the figure "
    "would appear in. Reply with the query only."
)

VERIFY_PROMPT = (
    "Question: {question}\n"
    "Proposed answer: {answer}\n"
    "Using ONLY the provided pages, is the proposed answer fully supported (same figure, unit and period)? "
    "Reply with exactly one word: YES or NO."
)

NOT_FOUND = "NOT FOUND"
