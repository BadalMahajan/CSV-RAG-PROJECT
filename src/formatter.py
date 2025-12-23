def format_parent_chunk(row: dict) -> str:
    """
    Full job as one chunk (parent)
    Convert a single job row dictionary into a formatted text block
    suitable for embeddings and RAG retrieval.

    Args:
        row (dict): A dictionary representing one job record

    Returns:
        str: Formatted job description text
    """
    return f"""
Job ID: {row.get("Job ID")}
Job Title: {row.get("Job Title")}
Company: {row.get("Company Name")}
Industry: {row.get("Industry")}
Department: {row.get("Department / Function")}
Role Category: {row.get("Role Category")}

Location: {row.get("Location")}
Work Mode: {row.get("Remote/Hybrid/Onsite")}
Employment Type: {row.get("Employment Type")}
Shift Timing: {row.get("Shift Timing")}
Work Authorization: {row.get("Work Authorization Req.")}

Experience Required: {row.get("Years of Exp. Required")}
Education Requirement: {row.get("Education Requirements")}

Salary Range: {row.get("Salary Min - Max")} {row.get("Salary Currency")}

Skills Required: {row.get("Skills Required")}
Must-Have Skills: {row.get("Must-Have Skills")}
Could-Have Skills: {row.get("Could-Have Skills")}
Technologies / Tools: {row.get("Technologies / Tools")}
Certifications Required: {row.get("Certifications Required")}

Job Summary:
{row.get("Job Summary/Description")}

Key Responsibilities:
{row.get("Key Responsibilities")}

Benefits & Perks:
{row.get("Benefits / Perks")}

Application Deadline: {row.get("Application Deadline")}
Source Portal: {row.get("Source Portal")}
Job URL: {row.get("Job URL")}
""".strip()

def format_child_chunks(row: dict) -> list[str]:
    """
    Split job into multiple smaller chunks:
    - Skills
    - Must-Have Skills
    - Could-Have Skills
    - Job Summary
    - Responsibilities
    """
    child_chunks = []

    if row.get("Skills Required"):
        child_chunks.append(f"Skills: {row['Skills Required']}")
    if row.get("Must-Have Skills"):
        child_chunks.append(f"Must-Have Skills: {row['Must-Have Skills']}")
    if row.get("Could-Have Skills"):
        child_chunks.append(f"Could-Have Skills: {row['Could-Have Skills']}")
    if row.get("Job Summary/Description"):
        child_chunks.append(f"Job Summary: {row['Job Summary/Description']}")
    if row.get("Key Responsibilities"):
        child_chunks.append(f"Responsibilities: {row['Key Responsibilities']}")

    return child_chunks
