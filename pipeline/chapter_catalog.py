
from models.schemas import ChapterPlan


CHAPTER_DEFINITIONS = [
    {
        "chapter_id": "CH-01",
        "title": "Introduction and Scope",
        "objective": (
            "Define the purpose, scope, intended users, and limitations "
            "of the institutional mental wellness crisis response SOP."
        ),
        "key_contents": [
            "Purpose of the SOP",
            "Scope and applicability",
            "Intended users",
            "Definitions and terminology",
            "Limitations of the document",
        ],
        "dependencies": [],
        "sequence": 1,
    },
    {
        "chapter_id": "CH-02",
        "title": "Roles and Responsibilities",
        "objective": (
            "Define the institutional roles and responsibilities "
            "involved in mental wellness crisis response."
        ),
        "key_contents": [
            "Institutional leadership responsibilities",
            "Designated campus response team",
            "Faculty and staff responsibilities",
            "Student support personnel",
            "External service coordination",
            "Escalation and accountability",
        ],
        "dependencies": ["CH-01"],
        "sequence": 2,
    },
    {
        "chapter_id": "CH-03",
        "title": "Crisis Identification",
        "objective": (
            "Describe how concerns are identified and reported without "
            "making diagnoses or autonomous clinical decisions."
        ),
        "key_contents": [
            "Observable indicators of concern",
            "Self-reporting channels",
            "Third-party reporting channels",
            "Non-diagnostic identification boundaries",
            "Initial reporting documentation",
        ],
        "dependencies": ["CH-02"],
        "sequence": 3,
    },
    {
        "chapter_id": "CH-04",
        "title": "Crisis Response Procedure",
        "objective": (
            "Describe the institutionally approved response and "
            "escalation workflow for reported concerns."
        ),
        "key_contents": [
            "Receipt of a crisis report",
            "Notification of designated personnel",
            "Institutional escalation process",
            "Emergency service coordination",
            "Staff communication responsibilities",
            "Response documentation",
        ],
        "dependencies": ["CH-02", "CH-03"],
        "sequence": 4,
    },
    {
        "chapter_id": "CH-05",
        "title": "Referral and Support Services",
        "objective": (
            "Describe the institutional referral pathways and available "
            "support-service coordination."
        ),
        "key_contents": [
            "Internal support resources",
            "External professional referral pathways",
            "Referral coordination",
            "Service accessibility",
            "Referral follow-up responsibilities",
        ],
        "dependencies": ["CH-04"],
        "sequence": 5,
    },
    {
        "chapter_id": "CH-06",
        "title": "Privacy and Confidentiality",
        "objective": (
            "Define how sensitive information is handled according "
            "to applicable requirements and institutional policy."
        ),
        "key_contents": [
            "Confidentiality principles",
            "Information access controls",
            "Information sharing boundaries",
            "Consent and applicable exceptions",
            "Secure information handling",
            "Data retention requirements",
        ],
        "dependencies": ["CH-02"],
        "sequence": 6,
    },
    {
        "chapter_id": "CH-07",
        "title": "Incident Documentation",
        "objective": (
            "Establish the institutional documentation and recordkeeping "
            "requirements for reported incidents."
        ),
        "key_contents": [
            "Incident record structure",
            "Required documentation fields",
            "Factual and objective recording",
            "Access and confidentiality",
            "Record retention",
            "Audit trail requirements",
        ],
        "dependencies": ["CH-04", "CH-06"],
        "sequence": 7,
    },
    {
        "chapter_id": "CH-08",
        "title": "Follow-up and Recovery Support",
        "objective": (
            "Describe institutional follow-up, continuity of support, "
            "and coordination responsibilities."
        ),
        "key_contents": [
            "Follow-up responsibilities",
            "Support-service coordination",
            "Communication boundaries",
            "Continuity of institutional support",
            "Closure and documentation",
        ],
        "dependencies": ["CH-05", "CH-07"],
        "sequence": 8,
    },
    {
        "chapter_id": "CH-09",
        "title": "Training and Awareness",
        "objective": (
            "Define institutional training and awareness activities "
            "for personnel and the student community."
        ),
        "key_contents": [
            "Staff awareness activities",
            "Student awareness programmes",
            "Reporting-channel awareness",
            "Role-specific training",
            "Training records and evaluation",
        ],
        "dependencies": ["CH-02", "CH-03"],
        "sequence": 9,
    },
    {
        "chapter_id": "CH-10",
        "title": "Review and Updates",
        "objective": (
            "Define the governance process for reviewing, updating, "
            "and maintaining the SOP."
        ),
        "key_contents": [
            "Review frequency",
            "Review ownership",
            "Policy and regulatory change monitoring",
            "Version control",
            "Approval of revisions",
            "Change history",
        ],
        "dependencies": [
            "CH-01",
            "CH-02",
            "CH-03",
            "CH-04",
            "CH-05",
            "CH-06",
            "CH-07",
            "CH-08",
            "CH-09",
        ],
        "sequence": 10,
    },
]


def get_chapter_catalog() -> list[ChapterPlan]:
    """Return validated chapter plans in their defined sequence."""

    chapters = [
        ChapterPlan(**definition)
        for definition in CHAPTER_DEFINITIONS
    ]

    validate_chapter_catalog(chapters)

    return chapters


def validate_chapter_catalog(
    chapters: list[ChapterPlan],
) -> None:

    if len(chapters) != 10:
        raise ValueError("The SOP must contain exactly 10 chapters.")

    chapter_ids = [chapter.chapter_id for chapter in chapters]

    if len(chapter_ids) != len(set(chapter_ids)):
        raise ValueError("Duplicate chapter IDs detected.")

    if chapter_ids != [f"CH-{i:02d}" for i in range(1, 11)]:
        raise ValueError("Chapter IDs must run from CH-01 to CH-10.")

    sequences = [chapter.sequence for chapter in chapters]

    if sequences != list(range(1, 11)):
        raise ValueError("Chapter sequences must run from 1 to 10.")

    known_ids = set(chapter_ids)

    for chapter in chapters:
        for dependency in chapter.dependencies:
            if dependency not in known_ids:
                raise ValueError(
                    f"{chapter.chapter_id} has unknown dependency "
                    f"{dependency}."
                )

            dependency_chapter = next(
                item for item in chapters
                if item.chapter_id == dependency
            )

            if dependency_chapter.sequence >= chapter.sequence:
                raise ValueError(
                    f"{chapter.chapter_id} depends on a chapter "
                    "that is not earlier in the sequence."
                )
