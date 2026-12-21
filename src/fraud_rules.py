# Independent Fraud Detection Rule Engine for RemoteGuard AI
# Checks 9 warning rules and returns plain dictionaries.
# These warnings never change the Linear SVM prediction.

import re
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


def make_warning(rule_id, category, title, severity, detected, explanation, action, significance):
    return {
        "rule_id": rule_id,
        "category": category,
        "title": title,
        "severity": severity,
        "detected_indicator": detected,
        "detected_pattern": detected,
        "explanation": explanation,
        "suggested_action": action,
        "risk_significance": significance,
    }


def _find_match(pattern, text):
    match = pattern.search(text)
    if match is not None:
        return match.group(0).strip()
    return None


def _extract_domain(value):
    val = safe_str(value).lower()
    if "@" in val:
        return val.split("@")[-1].strip()
    val = re.sub(r"^https?://", "", val)
    val = val.split("/")[0].split(":")[0]
    if val.startswith("www."):
        val = val[4:]
    return val.strip()


def evaluate_fraud_rules(record):
    warnings = []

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

    parts = [title, company_profile, description, requirements, benefits, salary_range]
    non_empty = []
    for p in parts:
        if p != "":
            non_empty.append(p)
    full_text = " ".join(non_empty)

    # Rule 1: Advance payment requests
    adv_pattern = re.compile(
        r"\b(?:advance\s+(?:payment|fee|deposit|charge)|upfront\s+(?:payment|fee|deposit|cost)|"
        r"wire\s+transfer|western\s+union|moneygram|gift\s*card|crypto\s*wallet|bitcoin|zelle|venmo|"
        r"pay\s+(?:before|in\s+advance)|send\s+money)\b",
        re.IGNORECASE,
    )
    adv_hit = _find_match(adv_pattern, full_text)
    if adv_hit is not None:
        warnings.append(
            make_warning(
                "advance_payment",
                "Payment",
                "Advance Payment Request Indicator",
                "High",
                adv_hit,
                "The posting mentions upfront payments, wire transfers, or non-refundable payment apps.",
                "Never send money, gift cards, or bank details before verified employment.",
                "Genuine employers do not ask job seekers to send money during hiring.",
            )
        )

    # Rule 2: Registration or security deposit fees
    reg_pattern = re.compile(
        r"\b(?:registration\s+(?:fee|fees|charge|charges|deposit|cost)|"
        r"application\s+(?:fee|fees|charge)|processing\s+(?:fee|fees|charge)|"
        r"security\s+deposit|refundable\s+deposit|verification\s+fee)\b",
        re.IGNORECASE,
    )
    reg_hit = _find_match(reg_pattern, full_text)
    if reg_hit is not None:
        warnings.append(
            make_warning(
                "registration_fee",
                "Payment",
                "Registration or Security Deposit Fee Indicator",
                "High",
                reg_hit,
                "The text mentions registration, application, processing, or refundable security fees.",
                "Do not pay any registration fee; check the company's official careers page.",
                "Registration fees are a very common job scam trick.",
            )
        )

    # Rule 3: Training fees
    train_pattern = re.compile(
        r"\b(?:training\s+(?:fee|fees|charge|cost|deposit)|certification\s+(?:fee|cost)|"
        r"pay\s+for\s+(?:your\s+)?training|onboarding\s+fee|paid\s+training\s+material)\b",
        re.IGNORECASE,
    )
    train_hit = _find_match(train_pattern, full_text)
    if train_hit is not None:
        warnings.append(
            make_warning(
                "training_fee",
                "Payment",
                "Training or Certification Fee Indicator",
                "High",
                train_hit,
                "The posting suggests applicants must pay for training or onboarding materials.",
                "Confirm independently before paying for any training material.",
                "Scammers often disguise upfront fees as mandatory training.",
            )
        )

    # Rule 4: Equipment deposit requests
    equip_pattern = re.compile(
        r"\b(?:equipment\s+(?:deposit|fee|cost|purchase)|starter\s+kit\s+(?:fee|cost|purchase)|"
        r"buy\s+(?:your\s+)?(?:own\s+)?(?:laptop|software|equipment)\s+from|"
        r"check\s+for\s+home\s+office\s+equipment|vendor\s+equipment)\b",
        re.IGNORECASE,
    )
    equip_hit = _find_match(equip_pattern, full_text)
    if equip_hit is not None:
        warnings.append(
            make_warning(
                "equipment_deposit",
                "Payment",
                "Equipment Deposit or Vendor Purchase Indicator",
                "High",
                equip_hit,
                "The posting asks applicants to pay an equipment deposit or buy gear from a vendor.",
                "Avoid check-reimbursement or vendor-purchase equipment requests.",
                "Fake-check equipment scams leave applicants losing money when checks bounce.",
            )
        )

    # Rule 5: Urgency phrases
    urg_pattern = re.compile(
        r"\b(?:urgent(?:ly)?\s*(?:hiring|needed|required|apply)|immediate\s*(?:start|hire|opening|response)|"
        r"hiring\s*(?:today|immediately|now)|apply\s*(?:now|today|immediately|asap)|"
        r"limited\s*(?:slots|positions|vacancies|spots|time)|act\s*(?:fast|now|immediately)|hurry\s+up)\b",
        re.IGNORECASE,
    )
    urg_hit = _find_match(urg_pattern, full_text)
    if urg_hit is not None:
        warnings.append(
            make_warning(
                "urgency_language",
                "Urgency",
                "Urgency & High-Pressure Language Indicator",
                "Moderate",
                urg_hit,
                "The text pushes candidates to apply or respond immediately.",
                "Take time to verify the company before sharing personal details.",
                "Urgency can be real, but scammers often use rush tactics to stop careful checking.",
            )
        )

    # Rule 6: Unrealistic income promises
    income_pattern = re.compile(
        r"(?:\b(?:guaranteed\s*(?:income|salary|pay|earnings)|quick\s*(?:cash|money)|easy\s*money|"
        r"unlimited\s*earning\s*potential|no\s*experience\s*(?:needed|required)[^.]{0,40}[$£€₹]\s*\d+|"
        r"earn\s*(?:up\s+to\s*)?[$£€₹]\s*\d{3,}(?:\s*(?:per|a|/)\s*(?:day|week|hour|hr)))\b|"
        r"[$£€₹]\s*[5-9]\d{2,}\s*(?:per|a|/)\s*(?:day|week))",
        re.IGNORECASE,
    )
    income_hit = _find_match(income_pattern, full_text)
    if income_hit is not None:
        warnings.append(
            make_warning(
                "unrealistic_income",
                "Urgency",
                "Unrealistic Income Promise Indicator",
                "Moderate",
                income_hit,
                "The posting promises very high short-term pay or guaranteed income.",
                "Compare the offered salary with normal market pay for similar roles.",
                "Unusually high pay for simple work is a frequent scam lure.",
            )
        )

    # Rule 7: Free webmail or chat apps
    webmail_pattern = re.compile(
        r"([a-z0-9._%+-]+@(?:gmail|yahoo|hotmail|outlook|aol|protonmail|proton|mail|yandex|gmx|icloud|live)\.[a-z]{2,})",
        re.IGNORECASE,
    )
    chat_pattern = re.compile(
        r"\b(?:whatsapp|telegram|signal|viber|kik|google\s*hangouts|text\s+me|dm\s+me|skype\s+interview\s+only)\b",
        re.IGNORECASE,
    )
    contact_text = recruiter_email + " " + full_text
    email_hit = _find_match(webmail_pattern, contact_text)
    chat_hit = _find_match(chat_pattern, contact_text)

    if recruiter_email != "":
        email_domain = _extract_domain(recruiter_email)
    else:
        email_domain = ""

    if email_hit is not None or (email_domain in FREE_WEBMAIL_DOMAINS) or chat_hit is not None:
        if email_hit is not None:
            detected_contact = email_hit
        elif email_domain in FREE_WEBMAIL_DOMAINS:
            detected_contact = recruiter_email
        else:
            detected_contact = chat_hit

        warnings.append(
            make_warning(
                "free_webmail_or_unofficial_channel",
                "Contact",
                "Free Webmail or Unofficial Contact Channel",
                "Moderate",
                detected_contact,
                "Recruiter contact uses a free webmail account or messaging app instead of a company email.",
                "Confirm the recruiter's identity on the company's official website.",
                "A single free-email sign does not prove fraud, though corporate hiring usually uses official domains.",
            )
        )

    # Rule 8: Suspicious domain or email/website mismatch
    website_domain = _extract_domain(company_website)
    domain_mismatch = False
    if email_domain != "" and website_domain != "" and (email_domain not in FREE_WEBMAIL_DOMAINS):
        if email_domain != website_domain and not email_domain.endswith("." + website_domain):
            domain_mismatch = True

    suspicious_tld_pattern = re.compile(
        r"(?:https?://)?[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:xyz|top|click|loan|work|tk|ml|ga|cf|gq|biz|info)\b"
        r"|(?:bit\.ly|tinyurl\.com|t\.co|rb\.gy|cutt\.ly)/[a-z0-9]+",
        re.IGNORECASE,
    )
    domain_hit = _find_match(suspicious_tld_pattern, company_website + " " + recruiter_email + " " + full_text)
    if domain_mismatch or domain_hit is not None:
        if domain_hit is not None:
            detected_domain = domain_hit
        else:
            detected_domain = "Email domain '" + email_domain + "' vs Website '" + website_domain + "'"
        warnings.append(
            make_warning(
                "suspicious_domain",
                "Contact",
                "Suspicious Domain or Email/Website Mismatch",
                "Moderate",
                detected_domain,
                "A shortened link, unusual domain ending, or email/website mismatch was spotted.",
                "Check the official company domain carefully before clicking links.",
                "Fake postings often use lookalike websites or URL shorteners.",
            )
        )

    # Rule 9: Missing company or role information
    missing_items = []
    if company_profile == "" or len(company_profile) < 25:
        missing_items.append("company profile")
    if requirements == "" or len(requirements) < 15:
        missing_items.append("job requirements")
    if description == "" or len(description) < 60:
        missing_items.append("complete job description")
    if has_logo == 0:
        missing_items.append("company logo")
    if company_name == "" and company_profile == "":
        missing_items.append("company name")

    if len(missing_items) >= 2:
        if len(missing_items) == 2:
            sev = "Low"
        else:
            sev = "Moderate"
        warnings.append(
            make_warning(
                "missing_company_info",
                "Company Information",
                "Incomplete Company or Role Information",
                sev,
                "Missing/sparse: " + ", ".join(missing_items),
                "Several company or job fields are missing or very short.",
                "Look up the company's official website and physical address independently.",
                "Missing details alone do not prove fraud, but they make verification harder.",
            )
        )

    return warnings
