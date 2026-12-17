"""
Independent Fraud Detection Rule Engine for RemoteGuard AI.

Evaluates job advertisements against transparent heuristic risk categories:
- Payment warnings (advance, registration, training, equipment deposit)
- Urgency & income warnings
- Contact & domain warnings
- Company information warnings

These warnings are displayed separately from the Linear SVM prediction and
never automatically override or alter the machine-learning output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from typing import Any, Dict, List

from src.preprocessing import coerce_binary, safe_str

FREE_WEBMAIL_DOMAINS = {
    "gmail.com",
    "yahoo.com",
    "hotmail.com",
    "outlook.com",
    "aol.com",
    "protonmail.com",
    "proton.me",
    "mail.com",
    "yandex.com",
    "gmx.com",
    "icloud.com",
    "live.com",
    "zoho.com",
}


@dataclass
class RuleWarning:
    rule_id: str
    category: str
    title: str
    severity: str  # "High", "Moderate", "Low"
    detected_indicator: str
    explanation: str
    suggested_action: str
    risk_significance: str

    def to_dict(self) -> Dict[str, str]:
        data = asdict(self)
        # Alias for backward compatibility in UI/tests
        data["detected_pattern"] = self.detected_indicator
        return data


def _find_match(pattern: re.Pattern[str], text: str) -> str | None:
    match = pattern.search(text)
    return match.group(0).strip() if match else None


def _extract_domain(value: str) -> str:
    val = safe_str(value).lower()
    if "@" in val:
        return val.split("@")[-1].strip()
    val = re.sub(r"^https?://", "", val)
    val = val.split("/")[0].split(":")[0]
    if val.startswith("www."):
        val = val[4:]
    return val.strip()


def evaluate_fraud_rules(record: Dict[str, Any]) -> List[Dict[str, str]]:
    """
    Run all independent fraud warning checks on a job advertisement record.
    Returns a list of structured warning dictionaries.
    """
    warnings: List[RuleWarning] = []

    title = safe_str(record.get("title", ""))
    company_name = safe_str(record.get("company_name", ""))
    company_profile = safe_str(record.get("company_profile", ""))
    description = safe_str(record.get("description", ""))
    requirements = safe_str(record.get("requirements", ""))
    benefits = safe_str(record.get("benefits", ""))
    salary_range = safe_str(record.get("salary_range", ""))
    recruiter_email = safe_str(record.get("recruiter_email", ""))
    company_website = safe_str(record.get("company_website", ""))
    has_logo = coerce_binary(record.get("has_company_logo", 0))

    full_text = " ".join(
        p for p in [title, company_profile, description, requirements, benefits, salary_range] if p
    )

    # 1. Advance payment requests
    adv_pattern = re.compile(
        r"\b(?:advance\s+(?:payment|fee|deposit|charge)|upfront\s+(?:payment|fee|deposit|cost)|"
        r"wire\s+transfer|western\s+union|moneygram|gift\s*card|crypto\s*wallet|bitcoin|zelle|venmo|"
        r"pay\s+(?:before|in\s+advance)|send\s+money)\b",
        re.IGNORECASE,
    )
    if hit := _find_match(adv_pattern, full_text):
        warnings.append(
            RuleWarning(
                rule_id="advance_payment",
                category="Payment",
                title="Advance Payment Request Indicator",
                severity="High",
                detected_indicator=hit,
                explanation="The posting references upfront payments, wire transfers, or irreversible payment channels.",
                suggested_action="Never transfer funds, buy gift cards, or share bank details before verified employment.",
                risk_significance="Legitimate employers do not require candidates to send money during hiring.",
            )
        )

    # 2. Registration / Security deposit fee requests
    reg_pattern = re.compile(
        r"\b(?:registration\s+(?:fee|fees|charge|charges|deposit|cost)|"
        r"application\s+(?:fee|fees|charge)|processing\s+(?:fee|fees|charge)|"
        r"security\s+deposit|refundable\s+deposit|verification\s+fee)\b",
        re.IGNORECASE,
    )
    if hit := _find_match(reg_pattern, full_text):
        warnings.append(
            RuleWarning(
                rule_id="registration_fee",
                category="Payment",
                title="Registration or Security Deposit Fee Indicator",
                severity="High",
                detected_indicator=hit,
                explanation="The text mentions registration, application, processing, or refundable security fees.",
                suggested_action="Do not pay any registration or refundable deposit; verify the employer on its official careers portal.",
                risk_significance="Fee-for-application schemes are one of the most frequent recruitment scam mechanisms.",
            )
        )

    # 3. Training fee requests
    train_pattern = re.compile(
        r"\b(?:training\s+(?:fee|fees|charge|cost|deposit)|certification\s+(?:fee|cost)|"
        r"pay\s+for\s+(?:your\s+)?training|onboarding\s+fee|paid\s+training\s+material)\b",
        re.IGNORECASE,
    )
    if hit := _find_match(train_pattern, full_text):
        warnings.append(
            RuleWarning(
                rule_id="training_fee",
                category="Payment",
                title="Training or Certification Fee Indicator",
                severity="High",
                detected_indicator=hit,
                explanation="The advertisement suggests candidates must pay for training, courses, or onboarding materials.",
                suggested_action="Confirm independently whether mandatory paid courses are legitimate; avoid paying recruiters directly.",
                risk_significance="Fraudulent recruiters often disguise advance-fee scams as mandatory paid training.",
            )
        )

    # 4. Equipment deposit requests
    equip_pattern = re.compile(
        r"\b(?:equipment\s+(?:deposit|fee|cost|purchase)|starter\s+kit\s+(?:fee|cost|purchase)|"
        r"buy\s+(?:your\s+)?(?:own\s+)?(?:laptop|software|equipment)\s+from|"
        r"check\s+for\s+home\s+office\s+equipment|vendor\s+equipment)\b",
        re.IGNORECASE,
    )
    if hit := _find_match(equip_pattern, full_text):
        warnings.append(
            RuleWarning(
                rule_id="equipment_deposit",
                category="Payment",
                title="Equipment Deposit or Vendor Purchase Indicator",
                severity="High",
                detected_indicator=hit,
                explanation="The posting asks candidates to pay an equipment deposit or buy hardware/software through a specific vendor.",
                suggested_action="Decline check-reimbursement or vendor-purchase equipment arrangements.",
                risk_significance="Counterfeit check and equipment scams leave applicants financially liable once checks bounce.",
            )
        )

    # 5. Urgency-related language
    urg_pattern = re.compile(
        r"\b(?:urgent(?:ly)?\s*(?:hiring|needed|required|apply)?|immediate\s*(?:start|hire|opening|response)|"
        r"hiring\s*(?:today|immediately|now)|apply\s*(?:now|today|immediately|asap)|"
        r"limited\s*(?:slots|positions|vacancies|spots|time)|act\s*(?:fast|now|immediately)|hurry\s+up)\b",
        re.IGNORECASE,
    )
    if hit := _find_match(urg_pattern, full_text):
        warnings.append(
            RuleWarning(
                rule_id="urgency_language",
                category="Urgency",
                title="Urgency & High-Pressure Language Indicator",
                severity="Moderate",
                detected_indicator=hit,
                explanation="The text uses high-pressure phrasing pushing candidates to apply or respond immediately.",
                suggested_action="Take time to research the company independently before sharing personal documents.",
                risk_significance="While urgent hiring can be genuine, scammers frequently use time pressure to prevent due diligence.",
            )
        )

    # 6. Unrealistic income promises
    income_pattern = re.compile(
        r"(?:\b(?:guaranteed\s*(?:income|salary|pay|earnings)|quick\s*(?:cash|money)|easy\s*money|"
        r"unlimited\s*earning\s*potential|no\s*experience\s*(?:needed|required)[^.]{0,40}[$£€₹]\s*\d+|"
        r"earn\s*(?:up\s+to\s*)?[$£€₹]\s*\d{3,}(?:\s*(?:per|a|/)\s*(?:day|week|hour|hr)))\b|"
        r"[$£€₹]\s*[5-9]\d{2,}\s*(?:per|a|/)\s*(?:day|week))",
        re.IGNORECASE,
    )
    if hit := _find_match(income_pattern, full_text):
        warnings.append(
            RuleWarning(
                rule_id="unrealistic_income",
                category="Urgency",
                title="Unrealistic Income Promise Indicator",
                severity="Moderate",
                detected_indicator=hit,
                explanation="The advertisement promises unusually high short-term pay or guaranteed earnings with minimal requirements.",
                suggested_action="Compare advertised compensation against standard market rates for the role.",
                risk_significance="Disproportionately high compensation for vague or entry-level duties is a common scam lure.",
            )
        )

    # 7. Free-webmail recruiter contacts & unofficial messaging channels
    webmail_pattern = re.compile(
        r"([a-z0-9._%+-]+@(?:gmail|yahoo|hotmail|outlook|aol|protonmail|proton|mail|yandex|gmx|icloud|live)\.[a-z]{2,})",
        re.IGNORECASE,
    )
    chat_pattern = re.compile(
        r"\b(?:whatsapp|telegram|signal|viber|kik|google\s*hangouts|text\s+me|dm\s+me|skype\s+interview\s+only)\b",
        re.IGNORECASE,
    )
    email_hit = _find_match(webmail_pattern, f"{recruiter_email} {full_text}")
    chat_hit = _find_match(chat_pattern, f"{recruiter_email} {full_text}")
    email_domain = _extract_domain(recruiter_email) if recruiter_email else ""
    if email_hit or (email_domain in FREE_WEBMAIL_DOMAINS) or chat_hit:
        detected = email_hit or (recruiter_email if email_domain in FREE_WEBMAIL_DOMAINS else chat_hit or "")
        warnings.append(
            RuleWarning(
                rule_id="free_webmail_or_unofficial_channel",
                category="Contact",
                title="Free Webmail or Unofficial Contact Channel",
                severity="Moderate",
                detected_indicator=detected,
                explanation="Recruiter communication relies on a free public webmail address or consumer chat app instead of a corporate email domain.",
                suggested_action="Verify the recruiter's identity via the organization's official website or LinkedIn company page.",
                risk_significance="A single free-email indicator does not prove fraud, but official corporate hiring normally uses verified corporate domains.",
            )
        )

    # 8. Suspicious domain patterns
    website_domain = _extract_domain(company_website)
    domain_mismatch = (
        bool(email_domain)
        and bool(website_domain)
        and email_domain not in FREE_WEBMAIL_DOMAINS
        and email_domain != website_domain
        and not email_domain.endswith("." + website_domain)
    )
    suspicious_tld_pattern = re.compile(
        r"(?:https?://)?[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:xyz|top|click|loan|work|tk|ml|ga|cf|gq|biz|info)\b"
        r"|(?:bit\.ly|tinyurl\.com|t\.co|rb\.gy|cutt\.ly)/[a-z0-9]+",
        re.IGNORECASE,
    )
    domain_hit = _find_match(suspicious_tld_pattern, f"{company_website} {recruiter_email} {full_text}")
    if domain_mismatch or domain_hit:
        detected = domain_hit or f"Email domain '{email_domain}' vs Website '{website_domain}'"
        warnings.append(
            RuleWarning(
                rule_id="suspicious_domain",
                category="Contact",
                title="Suspicious Domain or Email/Website Mismatch",
                severity="Moderate",
                detected_indicator=detected,
                explanation="A shortened URL, uncommon top-level domain, or mismatch between recruiter email and company website was detected.",
                suggested_action="Inspect the official domain registration and avoid clicking shortened or lookalike links.",
                risk_significance="Impersonation scams often use lookalike domains, URL shorteners, or mismatched contact domains.",
            )
        )

    # 9. Missing company / job information
    missing_items: List[str] = []
    if not company_profile or len(company_profile) < 25:
        missing_items.append("company profile")
    if not requirements or len(requirements) < 15:
        missing_items.append("job requirements")
    if not description or len(description) < 60:
        missing_items.append("complete job description")
    if not has_logo:
        missing_items.append("company logo")
    if not company_name and not company_profile:
        missing_items.append("company name")

    if len(missing_items) >= 2:
        warnings.append(
            RuleWarning(
                rule_id="missing_company_info",
                category="Company Information",
                title="Incomplete Company or Role Information",
                severity="Low" if len(missing_items) == 2 else "Moderate",
                detected_indicator="Missing/sparse: " + ", ".join(missing_items),
                explanation="Multiple organizational or role fields (profile, requirements, description, or logo) are missing or unusually sparse.",
                suggested_action="Confirm the company's legal registration, physical address, and open role listing directly.",
                risk_significance="Sparse metadata alone does not prove fraud, as genuine postings sometimes omit details, but limits independent verification.",
            )
        )

    return [w.to_dict() for w in warnings]
