# src/query_parser.py

from rapidfuzz import fuzz

KNOWN_LOCATIONS = [
    "remote", "onsite", "hybrid",
    "pune", "mumbai", "hyderabad"
]

KNOWN_ROLES = [
    "product manager",
    "software engineer",
    "ui/ux designer"
]

KNOWN_SKILLS = [
    "kubernetes", "docker", "aws",
    "python", "django", "react", "sql"
]

def extract_filters_from_query(query: str, threshold=80):
    q = query.lower()
    filters = {}

    # Location
    for loc in KNOWN_LOCATIONS:
        if fuzz.partial_ratio(loc, q) >= threshold:
            filters["Location"] = loc.title()
            break

    # Job Title
    for role in KNOWN_ROLES:
        if fuzz.partial_ratio(role, q) >= threshold:
            filters["Job Title"] = role.title()
            break

    # Skills
    skills = []
    for skill in KNOWN_SKILLS:
        if fuzz.partial_ratio(skill, q) >= threshold:
            skills.append(skill)

    if skills:
        filters["Skills"] = skills

    return filters
