"""Turn a job row into one parent chunk and several child chunks."""
from __future__ import annotations

from dataclasses import dataclass

from src.schema import Col

PARENT_FIELDS = [
    ("Job ID", Col.JOB_ID),
    ("Job Title", Col.TITLE),
    ("Company", Col.COMPANY),
    ("Industry", Col.INDUSTRY),
    ("Department", Col.DEPARTMENT),
    ("Role Category", Col.ROLE_CATEGORY),
    ("Location", Col.LOCATION),
    ("Work Mode", Col.WORK_MODE),
    ("Employment Type", Col.EMPLOYMENT_TYPE),
    ("Shift Timing", Col.SHIFT),
    ("Work Authorization", Col.WORK_AUTH),
    ("Experience Required", Col.EXPERIENCE),
    ("Education", Col.EDUCATION),
    ("Salary Range", Col.SALARY),
    ("Salary Currency", Col.CURRENCY),
    ("Skills Required", Col.SKILLS),
    ("Must-Have Skills", Col.MUST_HAVE),
    ("Could-Have Skills", Col.COULD_HAVE),
    ("Technologies / Tools", Col.TOOLS),
    ("Certifications", Col.CERTIFICATIONS),
    ("Job Summary", Col.SUMMARY),
    ("Key Responsibilities", Col.RESPONSIBILITIES),
    ("Benefits", Col.BENEFITS),
]

CHILD_FIELDS = [
    ("Skills", Col.SKILLS),
    ("Must-Have Skills", Col.MUST_HAVE),
    ("Could-Have Skills", Col.COULD_HAVE),
    ("Job Summary", Col.SUMMARY),
    ("Responsibilities", Col.RESPONSIBILITIES),
]


@dataclass(frozen=True)
class Chunk:
    row_id: int  # position of the job in the rows list
    kind: str  # "parent" or the child field label
    text: str


def job_header(row: dict) -> str:
    """Short identity line, e.g. 'J-101 | Product Manager | Acme | Pune | Remote'."""
    parts = [row.get(c, "") for c in (Col.JOB_ID, Col.TITLE, Col.COMPANY, Col.LOCATION, Col.WORK_MODE)]
    return " | ".join(p for p in parts if p)


def build_parent_chunk(row_id: int, row: dict) -> Chunk:
    lines = [f"{label}: {row[col]}" for label, col in PARENT_FIELDS if row.get(col)]
    return Chunk(row_id=row_id, kind="parent", text="\n".join(lines))


def build_child_chunks(row_id: int, row: dict) -> list[Chunk]:
    # Every child starts with the job header, so a chunk on its own still says
    # which job and company it belongs to (bug 2 in the old version).
    header = job_header(row)
    return [
        Chunk(row_id=row_id, kind=label, text=f"{header}\n{label}: {row[col]}")
        for label, col in CHILD_FIELDS
        if row.get(col)
    ]


def build_chunks(rows: list[dict]) -> tuple[list[Chunk], list[Chunk]]:
    parents = [build_parent_chunk(i, row) for i, row in enumerate(rows)]
    children = [c for i, row in enumerate(rows) for c in build_child_chunks(i, row)]
    return parents, children
