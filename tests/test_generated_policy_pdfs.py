"""Quality checks for the generated fictional company policy collection."""
from pathlib import Path

import pytest
from pypdf import PdfReader

OUTPUT = Path(__file__).resolve().parents[1] / 'output' / 'pdf'
FILES = [
    '01_leave_and_attendance_policy.pdf',
    '02_company_structure_and_governance.pdf',
    '03_salary_structure_and_benefits.pdf',
    '04_employee_code_of_conduct.pdf',
    '05_recruitment_onboarding_and_performance.pdf',
    '06_remote_work_and_information_security.pdf',
]


@pytest.mark.parametrize('filename', FILES)
def test_policy_pdf_has_six_substantive_readable_pages(filename):
    reader = PdfReader(OUTPUT / filename)
    assert not reader.is_encrypted
    assert len(reader.pages) == 6
    assert reader.metadata.author == 'Asteria Technologies Private Limited'
    for number, page in enumerate(reader.pages, start=1):
        text = page.extract_text()
        assert len(text.split()) >= 180
        assert 'FICTIONAL SAMPLE' in text
        assert f'{number} / 6' in text
        assert '\ufffd' not in text
        assert 590 < float(page.mediabox.width) < 600
        assert 840 < float(page.mediabox.height) < 845


def test_policy_collection_covers_distinct_aspects():
    texts = [' '.join(p.extract_text() for p in PdfReader(OUTPUT / f).pages) for f in FILES]
    topics = ['Earned leave', 'Workforce allocation', 'Gross, net', 'non-retaliation', 'Probation', 'Data classification']
    for text, topic in zip(texts, topics):
        assert topic.lower() in text.lower()
    assert len(set(texts)) == len(FILES)


def test_policy_salary_and_headcount_examples_are_consistent():
    salary = ' '.join(p.extract_text() for p in PdfReader(OUTPUT / FILES[2]).pages)
    structure = ' '.join(p.extract_text() for p in PdfReader(OUTPUT / FILES[1]).pages)
    assert 600_000 + 240_000 + 360_000 == 1_200_000
    assert sum([3, 48, 14, 16, 14, 7, 8, 10]) == 120
    assert round(120_000 * (0.4 * 0.8 + 0.3 * 1.0 + 0.3 * 0.9)) == 106_800
    for amount in ('600,000', '240,000', '360,000', '106,800'):
        assert amount in salary
    assert 'Total: 120' in structure
