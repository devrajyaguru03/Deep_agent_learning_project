"""Routing, lightweight database access and complete policy evidence."""
from unittest.mock import patch

import pytest

from app.document_rag import is_policy_question
from app.documents import collapse_overlapping_excerpts, page_chunks
from app.sql_tools import get_employee_filter_values, get_employee_schema


@pytest.mark.parametrize('question', [
    'Can I work from home?', 'May we work remotely?',
    'What are the working hours?', 'Explain the dress code',
])
def test_everyday_policy_questions_use_direct_route(question):
    assert is_policy_question(question)


@pytest.mark.parametrize('question', [
    'Which employees worked from home last month?',
    'Can I work from home and what is my remaining leave balance?',
    'Am I approved to work from home on Friday?',
    'Who used the remote work policy?',
])
def test_employee_records_keep_review(question):
    assert not is_policy_question(question)


def test_filter_lookup_matches_schema_without_date_coverage(employee_db):
    expected = get_employee_schema(db_path=employee_db)['filter_values']
    with patch('app.sql_tools._coverage', side_effect=AssertionError('Unused report work')):
        assert get_employee_filter_values(db_path=employee_db) == expected


def test_paragraph_rule_and_exception_stay_together():
    rule = 'Remote work eligibility\nTwo days are allowed. HR approval is required during onboarding.'
    text = 'Introduction. ' * 8 + '\n\n' + rule
    spans = list(page_chunks(text, 130, 15))
    assert any(rule in text[start:end] for start, end in spans)
    assert spans[0][0] == 0 and spans[-1][1] == len(text)
    assert all(end - start <= 130 for start, end in spans)


@pytest.mark.parametrize('text', ['', 'x', 'x' * 100, 'word ' * 100])
def test_chunking_preserves_every_character_and_terminates(text):
    spans = list(page_chunks(text, 30, 29))
    covered = set()
    for start, end in spans:
        covered.update(range(start, end))
    assert covered == set(range(len(text)))


def test_overlap_merge_retains_exception_and_scope():
    text = 'Allowed two days weekly. Manager approval required. HR approval during onboarding.'
    def excerpt(start, end, page=1):
        return dict(document_id='d', generation='g', page=page, start=start,
                    end=end, snippet=text[start:end], score=0.1, chunk_id=str(start))
    result = collapse_overlapping_excerpts([excerpt(0, 60), excerpt(20, len(text)), excerpt(0, 60, 2)])
    assert len(result) == 2
    assert result[0]['snippet'] == text
    assert result[1]['page'] == 2


def test_legacy_excerpts_without_offsets_remain_usable():
    excerpts = [dict(document_id='d', page=1, snippet='Rule', score=0.1)]
    assert collapse_overlapping_excerpts(excerpts) == excerpts
