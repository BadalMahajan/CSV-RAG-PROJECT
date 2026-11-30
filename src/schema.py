"""Column names of the jobs spreadsheet. Change them here if the sheet changes."""


class Col:
    JOB_ID = "Job ID"
    TITLE = "Job Title"
    COMPANY = "Company Name"
    INDUSTRY = "Industry"
    DEPARTMENT = "Department / Function"
    ROLE_CATEGORY = "Role Category"
    LOCATION = "Location"
    WORK_MODE = "Remote/Hybrid/Onsite"
    EMPLOYMENT_TYPE = "Employment Type"
    SHIFT = "Shift Timing"
    WORK_AUTH = "Work Authorization Req."
    EXPERIENCE = "Years of Exp. Required"
    EDUCATION = "Education Requirements"
    SALARY = "Salary Min - Max"
    CURRENCY = "Salary Currency"
    SKILLS = "Skills Required"
    MUST_HAVE = "Must-Have Skills"
    COULD_HAVE = "Could-Have Skills"
    TOOLS = "Technologies / Tools"
    CERTIFICATIONS = "Certifications Required"
    SUMMARY = "Job Summary/Description"
    RESPONSIBILITIES = "Key Responsibilities"
    BENEFITS = "Benefits / Perks"
    DEADLINE = "Application Deadline"
    SOURCE = "Source Portal"
    URL = "Job URL"


# Columns whose values are lists of skills (comma separated).
SKILL_COLUMNS = (Col.SKILLS, Col.MUST_HAVE, Col.COULD_HAVE, Col.TOOLS)

REQUIRED_COLUMNS = (Col.JOB_ID, Col.TITLE)
