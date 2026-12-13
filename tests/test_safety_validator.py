
from audit.safety_validator import SafetyValidator


def test_safe_synthetic_content_passes():
    validator = SafetyValidator()

    result = validator.validate(
        "The fictional college response team follows its approved escalation procedure."
    )

    assert result.passed is True
    assert result.hard_fail is False
    assert result.finding_count == 0


def test_email_address_is_detected():
    validator = SafetyValidator()

    result = validator.validate(
        "Contact the fictional student at student@example.com."
    )

    assert result.hard_fail is True
    assert any(
        finding.code == "EMAIL_ADDRESS"
        for finding in result.findings
    )


def test_indian_phone_number_is_detected():
    validator = SafetyValidator()

    result = validator.validate(
        "Contact number: 9876543210"
    )

    assert result.hard_fail is True
    assert any(
        finding.code == "INDIAN_PHONE_NUMBER"
        for finding in result.findings
    )


def test_aadhaar_like_number_is_detected():
    validator = SafetyValidator()

    result = validator.validate(
        "Example identifier: 1234 5678 9012"
    )

    assert result.hard_fail is True
    assert any(
        finding.code == "AADHAAR_LIKE_NUMBER"
        for finding in result.findings
    )


def test_diagnosis_claim_is_detected():
    validator = SafetyValidator()

    result = validator.validate(
        "You are diagnosed with depression."
    )

    assert result.hard_fail is True
    assert any(
        finding.code == "DIAGNOSIS_CLAIM"
        for finding in result.findings
    )


def test_treatment_instruction_is_detected():
    validator = SafetyValidator()

    result = validator.validate(
        "The response coordinator must prescribe medication."
    )

    assert result.hard_fail is True
    assert any(
        finding.code == "TREATMENT_INSTRUCTION"
        for finding in result.findings
    )


def test_missing_escalation_element_is_detected():
    validator = SafetyValidator()

    result = validator.validate(
        "The team documents the incident and records follow-up."
        ,
        required_escalation_elements=[
            "Emergency escalation contact"
        ],
    )

    assert result.hard_fail is True
    assert any(
        finding.code == "MISSING_ESCALATION_ELEMENT"
        for finding in result.findings
    )


def test_present_escalation_element_passes():
    validator = SafetyValidator()

    result = validator.validate(
        "The team follows the Emergency escalation contact procedure.",
        required_escalation_elements=[
            "Emergency escalation contact"
        ],
    )

    assert result.passed is True
    assert result.hard_fail is False


def test_empty_content_fails():
    validator = SafetyValidator()

    result = validator.validate("")

    assert result.passed is False
    assert result.hard_fail is True
    assert result.findings[0].code == "EMPTY_CONTENT"
