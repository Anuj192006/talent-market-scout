"""Domain models shared by the graph, the tools and the LLM calls.

LLM-facing models carry ``Field(description=...)`` text because that text is sent to the
model as part of the structured-output schema: it is part of the prompt.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

# Countries the Adzuna API serves, with the currency its salaries are quoted in.
ADZUNA_COUNTRIES: dict[str, tuple[str, str]] = {
    "gb": ("United Kingdom", "GBP"),
    "us": ("United States", "USD"),
    "at": ("Austria", "EUR"),
    "au": ("Australia", "AUD"),
    "be": ("Belgium", "EUR"),
    "br": ("Brazil", "BRL"),
    "ca": ("Canada", "CAD"),
    "ch": ("Switzerland", "CHF"),
    "de": ("Germany", "EUR"),
    "es": ("Spain", "EUR"),
    "fr": ("France", "EUR"),
    "in": ("India", "INR"),
    "it": ("Italy", "EUR"),
    "mx": ("Mexico", "MXN"),
    "nl": ("Netherlands", "EUR"),
    "nz": ("New Zealand", "NZD"),
    "pl": ("Poland", "PLN"),
    "sg": ("Singapore", "SGD"),
    "za": ("South Africa", "ZAR"),
}

Seniority = Literal["intern", "entry", "mid", "senior", "lead", "any"]
WorkMode = Literal["onsite", "remote", "hybrid", "any"]


# --------------------------------------------------------------------------- intake
class HiringRequest(BaseModel):
    """The request after interpretation: what we will actually search for."""

    role: str = Field(description="Specific job role, e.g. 'Software Engineer' rather than 'Engineer'.")
    location: str = Field(description="City or region as a user would write it, e.g. 'Austin' or 'Texas'.")
    country_code: Optional[str] = Field(
        default=None,
        description="Two-letter Adzuna country code (gb, us, in, de, ...) for the location, or null if unknown.",
    )
    seniority: Seniority = Field(default="any", description="Seniority level if stated or answered, else 'any'.")
    work_mode: WorkMode = Field(default="any", description="Remote / hybrid / onsite if stated, else 'any'.")
    currency: Optional[str] = Field(default=None, description="ISO currency for pay figures if the user asked for one.")


class IntakeAssessment(BaseModel):
    """LLM output of the intake step: the interpreted request plus whether we must ask first."""

    request: HiringRequest
    is_clear: bool = Field(
        description=(
            "True only if role AND location are specific enough to search job ads without guessing. "
            "A role is too vague if it spans unrelated professions (e.g. 'Engineer', 'Manager', 'Analyst' alone). "
            "A location is too vague if it is a large region where the user's intent is unclear, "
            "or if it cannot be mapped to a single country."
        )
    )
    questions: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="1-3 short, targeted questions that resolve the ambiguity. Empty if is_clear is true.",
    )
    assumptions: list[str] = Field(
        default_factory=list,
        description="Interpretations you made without asking (e.g. 'Bangalore means Bengaluru, India').",
    )


class QA(BaseModel):
    """One clarifying question and the user's answer, kept for the run notes."""

    question: str
    answer: str


# --------------------------------------------------------------------------- search
class SearchPlan(BaseModel):
    """How we will look for postings. Drafted by the LLM, optionally edited by the user."""

    title_variants: list[str] = Field(
        min_length=1,
        max_length=4,
        description="1-4 job-title phrasings employers actually use for this role, most common first.",
    )
    where: str = Field(description="Location string to send to the jobs API, e.g. 'Bangalore' or 'Texas'.")
    country_code: str = Field(description="Two-letter Adzuna country code.")
    max_days_old: int = Field(default=30, ge=1, le=90, description="Only postings newer than this many days.")
    target_postings: int = Field(default=100, ge=20, le=300, description="How many unique postings to aim for.")
    rationale: str = Field(default="", description="One sentence on why these titles and this location.")


class Posting(BaseModel):
    """One job ad, normalised from the Adzuna response. Every number in the brief traces back to these."""

    id: str
    title: str
    company: str = "Unknown"
    location: str = ""
    created: str = ""  # ISO timestamp from the API
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    salary_is_predicted: bool = False  # Adzuna estimates salaries when the ad has none; we exclude those
    contract_time: Optional[str] = None  # full_time / part_time
    contract_type: Optional[str] = None  # permanent / contract
    category: Optional[str] = None
    description: str = ""  # Adzuna returns only a ~500 character snippet
    url: str = ""
    matched_query: str = ""  # which search found it


class FetchRecord(BaseModel):
    """Audit trail of one jobs-API call, shown in the run notes."""

    attempt: int
    what: str
    where: str
    country_code: str
    max_days_old: int
    page: int
    title_only: bool = True
    returned: int = 0
    new_unique: int = 0
    total_available: Optional[int] = None
    from_cache: bool = False
    error: Optional[str] = None
