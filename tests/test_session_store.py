"""
Unit tests for Functions 21–25 (Storage & Session Management).
"""
import pandas as pd
import pytest

from backend.app.storage.session_store import (
    SessionStore,
    create_session,
    save_dataframe,
    load_dataframe,
    save_results,
    load_results,
    get_session_status,
    reset_session_store,
)


@pytest.fixture(autouse=True)
def clean_store():
    """Ensure session store is pristine before and after each test."""
    reset_session_store()
    yield
    reset_session_store()


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame({
        "transaction_id": ["TX001", "TX002"],
        "amount": [1000.0, 2000.0],
        "account_head": ["Sales", "Purchases"],
    })


def _sample_results_df() -> pd.DataFrame:
    return pd.DataFrame({
        "transaction_id": ["TX001", "TX002"],
        "composite_score": [0.15, 0.85],
        "risk_tier": ["LOW", "HIGH"],
    })


def test_create_session_unique_and_non_empty():
    """Test 1: create_session generates unique, non-empty, URL-safe UUID strings."""
    s1 = create_session()
    s2 = create_session()

    assert isinstance(s1, str)
    assert len(s1) >= 16
    assert s1 != s2
    assert get_session_status(s1) == "created"


def test_session_isolation():
    """Test 2: Sessions are completely isolated; data in A is not visible in B."""
    s1 = create_session()
    s2 = create_session()

    df1 = pd.DataFrame({"transaction_id": ["T1"], "amount": [100.0]})
    df2 = pd.DataFrame({"transaction_id": ["T2"], "amount": [200.0]})

    save_dataframe(s1, df1)
    save_dataframe(s2, df2)

    loaded1 = load_dataframe(s1)
    loaded2 = load_dataframe(s2)

    assert loaded1.iloc[0]["transaction_id"] == "T1"
    assert loaded2.iloc[0]["transaction_id"] == "T2"


def test_save_load_dataframe_round_trip():
    """Test 3: Normal save and load round-trip preserves exact DataFrame content."""
    s = create_session()
    df = _sample_df()

    save_dataframe(s, df)
    loaded = load_dataframe(s)

    pd.testing.assert_frame_equal(df, loaded)
    assert get_session_status(s) == "ready"


def test_dataframe_defensive_copy_immutability():
    """Test 4: Mutating the retrieved DataFrame does not mutate stored state."""
    s = create_session()
    df = _sample_df()
    save_dataframe(s, df)

    # Load and mutate
    loaded = load_dataframe(s)
    loaded.loc[0, "amount"] = 999999.0

    # Reload from store - must retain original 1000.0
    reloaded = load_dataframe(s)
    assert reloaded.loc[0, "amount"] == 1000.0


def test_save_load_results_round_trip():
    """Test 5: Results save and load round-trip preserves content and updates status."""
    s = create_session()
    save_dataframe(s, _sample_df())
    res_df = _sample_results_df()

    save_results(s, res_df, summary={"total": 2, "flagged": 1})
    loaded_res = load_results(s)

    pd.testing.assert_frame_equal(res_df, loaded_res)
    assert get_session_status(s) == "completed"


def test_results_defensive_copy_immutability():
    """Test 6: Mutating retrieved results does not mutate stored results."""
    s = create_session()
    res_df = _sample_results_df()
    save_results(s, res_df)

    loaded = load_results(s)
    loaded.loc[0, "composite_score"] = 0.0

    reloaded = load_results(s)
    assert reloaded.loc[0, "composite_score"] == 0.15


def test_missing_session_raises_keyerror():
    """Test 7: Accessing non-existent session raises KeyError."""
    with pytest.raises(KeyError, match="not found"):
        load_dataframe("non_existent_session_id")

    with pytest.raises(KeyError, match="not found"):
        load_results("non_existent_session_id")

    with pytest.raises(KeyError, match="not found"):
        save_dataframe("non_existent_session_id", _sample_df())


def test_dataframe_not_saved_raises_keyerror():
    """Test 8: Loading DataFrame before saving raises KeyError."""
    s = create_session()
    with pytest.raises(KeyError, match="No transaction DataFrame found"):
        load_dataframe(s)


def test_results_not_saved_raises_keyerror():
    """Test 9: Loading results before analysis raises KeyError."""
    s = create_session()
    save_dataframe(s, _sample_df())
    with pytest.raises(KeyError, match="No analysis results found"):
        load_results(s)


def test_invalid_types_raise_typeerror():
    """Test 10: Saving non-DataFrame objects raises TypeError."""
    s = create_session()
    with pytest.raises(TypeError, match="Expected pandas DataFrame"):
        save_dataframe(s, {"not": "a_dataframe"})  # type: ignore

    with pytest.raises(TypeError, match="Expected pandas DataFrame"):
        save_results(s, [1, 2, 3])  # type: ignore
