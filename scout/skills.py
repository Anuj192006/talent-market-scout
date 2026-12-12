"""Skill-name normalisation and a dictionary-based fallback extractor.

The LLM extracts skills per posting; this module merges spelling variants ("Postgres",
"postgresql", "Postgre SQL" -> "PostgreSQL") so each skill is counted once per posting.
If the LLM is unavailable, ``extract_skills`` finds known skills in the text instead.
"""

from __future__ import annotations

import re

# canonical name -> aliases (lower-case). Canonical names are matched too.
SKILL_ALIASES: dict[str, list[str]] = {
    # data & analytics
    "SQL": ["sql", "t-sql", "tsql", "pl/sql", "plsql", "sql queries", "structured query language"],
    "PostgreSQL": ["postgres", "postgre sql", "postgre", "psql"],
    "MySQL": ["my sql"],
    "Microsoft SQL Server": ["sql server", "mssql", "ms sql"],
    "Oracle Database": ["oracle db", "oracle"],
    "MongoDB": ["mongo", "mongo db"],
    "Excel": ["ms excel", "microsoft excel", "advanced excel", "excel vba", "spreadsheets"],
    "Power BI": ["powerbi", "power-bi", "microsoft power bi", "pbi"],
    "Tableau": ["tableau desktop"],
    "Looker": ["looker studio", "google data studio", "data studio"],
    "Python": ["python3", "python 3", "py"],
    "R": ["r programming", "r language"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "Statistics": ["statistical analysis", "statistical modeling", "statistical modelling", "stats"],
    "Machine Learning": ["ml", "machine-learning"],
    "Deep Learning": ["dl"],
    "Data Visualization": ["data visualisation", "visualization", "visualisation", "dashboards", "dashboarding"],
    "ETL": ["etl pipelines", "elt", "data pipelines"],
    "Data Modeling": ["data modelling", "dimensional modeling", "dimensional modelling"],
    "Spark": ["apache spark", "pyspark"],
    "Hadoop": ["apache hadoop"],
    "Kafka": ["apache kafka"],
    "Airflow": ["apache airflow"],
    "Snowflake": ["snowflake db"],
    "Databricks": ["databricks"],
    "dbt": ["data build tool"],
    "Google Analytics": ["ga4", "google analytics 4"],
    "A/B Testing": ["ab testing", "a/b tests", "experimentation"],
    "SAS": ["sas programming"],
    "SPSS": ["ibm spss"],
    # software
    "JavaScript": ["js", "javascript es6", "es6", "ecmascript"],
    "TypeScript": ["ts"],
    "Java": ["java 8", "java 11", "java 17", "core java"],
    "C#": ["c sharp", "csharp"],
    "C++": ["cpp", "c plus plus"],
    "Go": ["golang"],
    "Rust": ["rust lang"],
    "Ruby": ["ruby on rails", "rails", "ror"],
    "PHP": ["php7", "php 8"],
    "Kotlin": ["kotlin"],
    "Swift": ["swift ui", "swiftui"],
    "React": ["react.js", "reactjs", "react js"],
    "Angular": ["angular.js", "angularjs"],
    "Vue.js": ["vue", "vuejs", "vue js"],
    "Node.js": ["node", "nodejs", "node js"],
    "Next.js": ["nextjs", "next js"],
    "Django": ["django rest framework", "drf"],
    "Flask": ["flask"],
    "FastAPI": ["fast api"],
    "Spring Boot": ["spring", "springboot", "spring framework"],
    ".NET": ["dotnet", "dot net", "asp.net", ".net core", "asp.net core"],
    "REST APIs": ["rest", "rest api", "restful", "restful apis", "apis", "api development"],
    "GraphQL": ["graph ql"],
    "Microservices": ["micro services", "microservice architecture"],
    "AWS": ["amazon web services", "aws cloud"],
    "Azure": ["microsoft azure", "azure cloud"],
    "GCP": ["google cloud", "google cloud platform"],
    "Docker": ["containers", "containerization", "containerisation"],
    "Kubernetes": ["k8s", "eks", "aks", "gke"],
    "Terraform": ["terraform iac"],
    "CI/CD": ["ci cd", "cicd", "continuous integration", "continuous delivery", "jenkins pipelines"],
    "Jenkins": ["jenkins"],
    "Git": ["github", "gitlab", "version control", "bitbucket"],
    "Linux": ["unix", "bash", "shell scripting"],
    "Agile": ["scrum", "agile methodologies", "kanban"],
    "System Design": ["distributed systems", "software architecture"],
    "Testing": ["unit testing", "test automation", "automated testing", "tdd", "qa"],
    "LLMs": ["large language models", "genai", "generative ai", "gen ai"],
    # engineering & business
    "AutoCAD": ["auto cad", "autocad civil 3d", "civil 3d"],
    "SolidWorks": ["solid works"],
    "MATLAB": ["matlab"],
    "Project Management": ["pmp", "project planning"],
    "Stakeholder Management": ["stakeholder communication", "stakeholder engagement"],
    "Communication": ["communication skills", "verbal communication", "written communication"],
    "Problem Solving": ["problem-solving", "analytical skills", "analytical thinking"],
    "SAP": ["sap erp", "sap s/4hana", "s/4hana"],
    "Salesforce": ["sfdc", "salesforce crm"],
    "JIRA": ["jira"],
}

_ALIAS_TO_CANONICAL: dict[str, str] = {}
for canonical, aliases in SKILL_ALIASES.items():
    _ALIAS_TO_CANONICAL[canonical.lower()] = canonical
    for alias in aliases:
        _ALIAS_TO_CANONICAL[alias] = canonical

# Soft skills are real but say little about the market; they are kept out of "lead skills".
SOFT_SKILLS = {"Communication", "Problem Solving", "Stakeholder Management", "Agile"}

# Too generic, or too short, to count with a full-text phrase search: "Testing" also matches
# "drug testing" in legal boilerplate, "AI" matches "an AI-powered company", "R" matches
# anything. These are still counted per posting from snippets, just never measured.
UNMEASURABLE = {"AI", "Artificial Intelligence", "Testing", "Data Analytics", "Business Intelligence",
                "System Design", "Data Visualization", "Statistics", "Microservices", "REST APIs",
                "LLMs", "Project Management", "R", "Go", "C"}

_SPACES = re.compile(r"\s+")


def normalize_skill(name: str) -> str | None:
    """Map a raw skill string to one canonical name. Returns None for empty / junk values."""
    raw = _SPACES.sub(" ", (name or "").strip().strip(".,;:()[]")).strip()
    if not raw or len(raw) > 40:
        return None
    key = raw.lower()
    if key in _ALIAS_TO_CANONICAL:
        return _ALIAS_TO_CANONICAL[key]
    # Unknown skill: keep it, in a stable casing so "data cleaning" == "Data Cleaning".
    return raw if any(c.isupper() for c in raw[1:]) else raw[:1].upper() + raw[1:].lower()


def normalize_skills(names: list[str]) -> list[str]:
    """Normalise and de-duplicate one posting's skills (counted once per posting)."""
    seen: dict[str, None] = {}
    for n in names:
        canonical = normalize_skill(n)
        if canonical:
            seen.setdefault(canonical, None)
    return list(seen)


# Fallback extractor ------------------------------------------------------------------
def _pattern(term: str) -> str:
    return r"(?<![A-Za-z0-9])" + re.escape(term) + r"(?![A-Za-z0-9])"


# Very short aliases ("r", "go", "js", "ts", "ml") cause false positives in free text, so the
# text extractor only uses aliases of 3+ characters plus a few safe short canonical names.
_SAFE_SHORT = {"SQL", "AWS", "GCP", "ETL", "SAP", "SAS", "C#", "C++", "Git", ".NET", "dbt"}
# Ordinary English words (or employer names) that are skills only in context.
_AMBIGUOUS_IN_TEXT = {"node", "rest", "apis", "stats", "spring", "rails", "swift", "containers",
                      "oracle", "visualization", "visualisation", "dashboards", "experimentation",
                      "go", "r", "py", "ts", "js", "ml", "dl", "qa", "unix", "bash"}
_TEXT_TERMS = sorted(
    {(t, c) for t, c in _ALIAS_TO_CANONICAL.items()
     if (len(t) >= 3 or c in _SAFE_SHORT) and t not in _AMBIGUOUS_IN_TEXT},
    key=lambda tc: -len(tc[0]),
)
_TEXT_RE = [(re.compile(_pattern(t), re.IGNORECASE), c) for t, c in _TEXT_TERMS]


def extract_skills(text: str) -> list[str]:
    """Find known skills in free text (used only when the LLM is unavailable)."""
    found: dict[str, None] = {}
    for regex, canonical in _TEXT_RE:
        if regex.search(text):
            found.setdefault(canonical, None)
    return list(found)
