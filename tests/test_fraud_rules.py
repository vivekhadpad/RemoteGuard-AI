"""Unit tests for the independent fraud detection rule engine."""

from __future__ import annotations

from src.fraud_rules import evaluate_fraud_rules


def test_rule_engine_detects_payment_urgency_contact_and_missing_company():
    scam_ad = {
        "company_name": "",
        "company_profile": "",
        "title": "Urgent Remote Data Entry - Immediate Start",
        "description": (
            "Limited slots! Apply immediately and earn $4000 per week with no experience needed. "
            "Pay a refundable $75 registration fee and equipment deposit via Zelle. "
            "Contact recruiter@gmail.com or WhatsApp."
        ),
        "requirements": "",
        "benefits": "",
        "has_company_logo": 0,
        "recruiter_email": "recruiter@gmail.com",
        "company_website": "http://remote-portal.xyz",
    }
    warnings = evaluate_fraud_rules(scam_ad)
    rule_ids = {w["rule_id"] for w in warnings}

    assert "advance_payment" in rule_ids
    assert "registration_fee" in rule_ids
    assert "equipment_deposit" in rule_ids
    assert "urgency_language" in rule_ids
    assert "unrealistic_income" in rule_ids
    assert "free_webmail_or_unofficial_channel" in rule_ids
    assert "suspicious_domain" in rule_ids
    assert "missing_company_info" in rule_ids

    for w in warnings:
        assert "title" in w and w["title"]
        assert "detected_indicator" in w and w["detected_indicator"]
        assert "explanation" in w and w["explanation"]
        assert "suggested_action" in w and w["suggested_action"]


def test_rule_engine_training_fee_and_domain_mismatch():
    ad = {
        "company_name": "Acme Corp",
        "company_profile": "Acme Corp builds enterprise software systems globally with 500 staff.",
        "title": "Junior QA Analyst",
        "description": (
            "Responsible for writing test plans and automated regression suites. "
            "New hires must pay a training fee before onboarding."
        ),
        "requirements": "Bachelor's degree in Computer Science and 2 years QA experience.",
        "has_company_logo": 1,
        "recruiter_email": "hr@acme-careers-portal.com",
        "company_website": "https://acmecorp.com",
    }
    warnings = evaluate_fraud_rules(ad)
    rule_ids = {w["rule_id"] for w in warnings}
    assert "training_fee" in rule_ids
    assert "suspicious_domain" in rule_ids


def test_rule_engine_clean_legitimate_ad_triggers_no_warnings():
    clean_ad = {
        "company_name": "Northstar Cloud Analytics Inc.",
        "company_profile": "Northstar Cloud Analytics builds enterprise cloud observability platforms in Austin and Toronto.",
        "title": "Backend Software Engineer",
        "description": "Design and maintain scalable Python microservices, REST APIs, and automated CI/CD test pipelines.",
        "requirements": "3+ years Python, PostgreSQL, Docker, and distributed systems experience.",
        "benefits": "Medical insurance, 401k match, paid leave.",
        "has_company_logo": 1,
        "recruiter_email": "talent@northstarcloud.io",
        "company_website": "https://northstarcloud.io",
    }
    warnings = evaluate_fraud_rules(clean_ad)
    assert warnings == []
