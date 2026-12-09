from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app import main
from app.policy_dataset import migrate_policy_dataset
from app.runtime import ThreadRuntime
from app.seed_employee_db import seed_database


@pytest.fixture
def employee_db(tmp_path):
    path = tmp_path / "employees.sqlite3"
    seed_database(path)
    return path


@pytest.fixture
def policy_db(employee_db):
    migrate_policy_dataset(employee_db)
    return employee_db


@pytest.fixture
def client(tmp_path, monkeypatch, employee_db):
    monkeypatch.setattr(main, "STORAGE_DIR", tmp_path)
    monkeypatch.setattr(
        main,
        "load_settings",
        Mock(
            return_value=SimpleNamespace(document_admin_api_key=SecretStr("test-admin"))
        ),
    )
    monkeypatch.setattr(main, "initialize_providers", Mock(return_value=object()))
    monkeypatch.setattr(
        main,
        "ThreadRuntime",
        lambda path, **kwargs: ThreadRuntime(path, db_path=employee_db),
    )
    with TestClient(main.app, headers={"X-Document-Admin-Key": "test-admin"}) as client:
        yield client
    assert not hasattr(main.app.state, "runtime")
