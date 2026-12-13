"""Renders a ``MarketBrief`` as readable Markdown (the JSON is the brief itself)."""

from __future__ import annotations

from .brief import MarketBrief
from .facts import fmt_money

_BADGE = {"High": "🟢 High", "Medium": "🟡 Medium", "Low": "⚪ Low"}
_OUTLOOK = {"Favourable": "🟢 Favourable", "Competitive": "🟠 Competitive", "Hard to fill": "🔴 Hard to fill"}
MAX_EVIDENCE_ROWS = 25


def _cell(text: str) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def render_markdown(b: MarketBrief) -> str:
    rn = b.run_notes
    out = [f"# Talent market brief: {b.role}, {b.location}", "",
           f"*Generated {rn.generated_at} from {rn.relevant_postings} relevant job postings (Adzuna).*", "",
           "## Summary", "", b.summary, "",
           "## Hiring outlook", "", f"**{_OUTLOOK[b.hiring_outlook.rating]}**: {b.hiring_outlook.reason}", ""]

    out += ["## Insights", "", "| Finding | Confidence | Postings |", "|---|---|---|"]
    for i in b.insights:
        out.append(f"| {_cell(i.finding)} | {_BADGE[i.confidence]} | {i.postings} |")
    out += ["", "<details><summary>Why each confidence level</summary>", ""]
    out += [f"- **{i.id}**: {i.confidence}, {i.confidence_reason}" for i in b.insights]
    out += ["", "</details>", ""]

    r = b.recommendations
    out += ["## Recommendations", "", f"- **Job title:** {r.job_title} ({r.title_basis})"]
    if r.salary_band:
        sb = r.salary_band
        out.append(f"- **Salary band:** {fmt_money(sb.low, sb.currency)} to {fmt_money(sb.high, sb.currency)} "
                   f"a year, median {fmt_money(sb.median, sb.currency)} ({sb.basis})")
        if sb.converted:
            c = sb.converted
            out.append(f"  - In {c.currency}: about {fmt_money(c.low, c.currency)} to {fmt_money(c.high, c.currency)}, "
                       f"median {fmt_money(c.median, c.currency)} (1 {sb.currency} = {c.rate:g} {c.currency}, "
                       f"{c.source}, {c.rate_date})")
    else:
        out.append("- **Salary band:** not enough postings state a salary to recommend one")
    out.append(f"- **Lead the job description with:** {', '.join(r.lead_skills) or 'n/a'} ({r.skills_basis})")
    out.append("")

    out += ["## Run notes", ""]
    out.append(f"- **Request:** \"{rn.request}\"")
    if rn.interpreted_as:
        q = rn.interpreted_as
        out.append(f"- **Interpreted as:** {q.role} in {q.location} ({(q.country_code or '?').upper()}), "
                   f"seniority {q.seniority}, work mode {q.work_mode}, currency {q.currency}")
    if rn.questions_asked:
        out.append("- **Questions asked:**")
        out += [f"  - Q: {qa.question}\n    A: {qa.answer}" for qa in rn.questions_asked]
    else:
        out.append("- **Questions asked:** none (the request was clear)")
    if rn.search_plan:
        sp = rn.search_plan
        out.append(f"- **Search plan:** titles {', '.join(sp.title_variants)}; location "
                   f"{sp.where or 'whole country'}; last {sp.max_days_old} days")
    out.append(f"- **Postings:** {rn.postings_fetched} unique fetched, {rn.postings_analysed} analysed, "
               f"{rn.relevant_postings} relevant; {len(rn.api_calls)} API calls over {rn.fetch_attempts} attempt(s)")
    for label, items in (("Assumptions", rn.assumptions), ("Data quality", rn.data_quality), ("Warnings", rn.warnings)):
        if items:
            out.append(f"- **{label}:**")
            out += [f"  - {x}" for x in items]
    out.append("")

    if rn.api_calls:
        out += ["<details><summary>API calls</summary>", "",
                "| Attempt | Query | Where | Days | Page | Returned | Available | Cached | Error |",
                "|---|---|---|---|---|---|---|---|---|"]
        for c in rn.api_calls:
            out.append(f"| {c.attempt} | {_cell(c.what)} | {_cell(c.where or 'country')} | {c.max_days_old} | {c.page} "
                       f"| {c.returned} | {c.total_available if c.total_available is not None else '-'} "
                       f"| {'yes' if c.from_cache else 'no'} | {_cell(c.error or '')} |")
        out += ["", "</details>", ""]

    if b.evidence:
        out += ["## Evidence", "",
                f"Every number above is computed from these postings ({len(b.evidence)} relevant; "
                f"first {min(len(b.evidence), MAX_EVIDENCE_ROWS)} shown, all in the JSON).", "",
                "| Id | Title | Company | Posted | Salary stated |", "|---|---|---|---|---|"]
        for e in b.evidence[:MAX_EVIDENCE_ROWS]:
            pay = "estimate (excluded)" if e.salary_is_predicted else (
                f"{e.salary_min:,.0f} to {e.salary_max:,.0f}" if e.salary_min and e.salary_max
                else f"{(e.salary_min or e.salary_max):,.0f}" if (e.salary_min or e.salary_max) else "no")
            out.append(f"| [{e.id}]({e.url}) | {_cell(e.title)} | {_cell(e.company)} | {e.created[:10]} | {pay} |")
        out.append("")
    return "\n".join(out)
