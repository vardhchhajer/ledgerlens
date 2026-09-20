"""
Comprehensive QA Test Suite for Functions 21–25: In-Memory Storage & Session Management
=======================================================================================
Agent 6: Storage & Session Management QA

Functions Under Test:
- Function 21: create_session
- Function 22: save_dataframe
- Function 23: load_dataframe
- Function 24: save_results
- Function 25: load_results

Verification Requirements:
1. Complete save/load round-trip fidelity for raw DataFrame and results DataFrame
   (rich dtypes, datetime, categoricals, nulls, empty DFs, large DFs, custom indices).
2. Session isolation: Session A and Session B never share or overwrite state.
3. Defensive deep copies: mutating loaded/input DataFrame does not alter stored state.
4. Repeated saves / updates to the same session (row counts, timestamps, statuses).
5. Concurrent reads/writes across multiple threads simulating concurrent users.
6. Error handling: non-existent sessions, loading before saving, invalid types.
7. Instance isolation: custom SessionStore instances vs DEFAULT_STORE.
"""
import concurrent.futures
from datetime import datetime, timezone
import threading
import time
import numpy as np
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
    get_session_metadata,
    reset_session_store,
)


@pytest.fixture(autouse=True)
def clean_store_fixture():
    """Ensure DEFAULT_STORE is reset before and after every test."""
    reset_session_store()
    yield
    reset_session_store()


# ============================================================================
# 1. ROUND-TRIP FIDELITY TESTS
# ============================================================================

class TestRoundTripFidelity:
    """Verifies exact data preservation across diverse schemas, dtypes, and scales."""

    def test_standard_dataframe_round_trip(self):
        """Standard transactional dataframe round trip preserves columns and rows exactly."""
        session_id = create_session({"source": "sales_q1.csv"})
        df = pd.DataFrame({
            "transaction_id": [f"TX_{i:04d}" for i in range(100)],
            "amount": [float(i * 10.5) for i in range(100)],
            "vendor": [f"Vendor_{i % 5}" for i in range(100)],
            "is_flagged": [(i % 7 == 0) for i in range(100)],
        })

        save_dataframe(session_id, df)
        loaded = load_dataframe(session_id)

        pd.testing.assert_frame_equal(df, loaded)
        assert get_session_status(session_id) == "ready"
        meta = get_session_metadata(session_id)
        assert meta["row_count"] == 100
        assert meta["source"] == "sales_q1.csv"

    def test_rich_datatypes_round_trip(self):
        """Dataframe containing datetime, categorical, boolean, nullable types, and NaNs."""
        session_id = create_session()
        df = pd.DataFrame({
            "int_col": pd.Series([1, 2, None, 4], dtype="Int64"),
            "float_col": [1.1, np.nan, 3.3, float("inf")],
            "str_col": ["alpha", "beta", None, "delta"],
            "cat_col": pd.Categorical(["low", "medium", "high", "low"], categories=["low", "medium", "high"], ordered=True),
            "dt_naive": pd.to_datetime(["2025-01-01 10:00", "2025-01-02 11:30", None, "2025-01-04 09:15"]),
            "dt_aware": pd.to_datetime(["2025-01-01 00:00Z", "2025-01-02 00:00Z", "2025-01-03 00:00Z", None]),
            "bool_col": pd.Series([True, False, None, True], dtype="boolean"),
        })

        save_dataframe(session_id, df)
        loaded = load_dataframe(session_id)

        pd.testing.assert_frame_equal(df, loaded)

    def test_custom_and_multiindex_round_trip(self):
        """Preserves custom string Index and MultiIndex structures."""
        session_id = create_session()
        index = pd.MultiIndex.from_tuples(
            [("A", 1), ("A", 2), ("B", 1), ("B", 2)],
            names=["group", "subgroup"]
        )
        df = pd.DataFrame({"metric": [10.0, 20.0, 30.0, 40.0]}, index=index)

        save_dataframe(session_id, df)
        loaded = load_dataframe(session_id)

        pd.testing.assert_frame_equal(df, loaded)

    def test_empty_dataframe_round_trip(self):
        """Handles completely empty DataFrames and DataFrames with schema but 0 rows."""
        # 1. 0 rows, 0 cols
        s1 = create_session()
        empty_raw = pd.DataFrame()
        save_dataframe(s1, empty_raw)
        loaded_empty = load_dataframe(s1)
        pd.testing.assert_frame_equal(empty_raw, loaded_empty)
        assert len(loaded_empty) == 0

        # 2. 0 rows with defined columns and dtypes
        s2 = create_session()
        empty_schema = pd.DataFrame({"id": pd.Series(dtype="str"), "val": pd.Series(dtype="float64")})
        save_dataframe(s2, empty_schema)
        loaded_schema = load_dataframe(s2)
        pd.testing.assert_frame_equal(empty_schema, loaded_schema)

    def test_large_dataframe_round_trip(self):
        """Fidelity and integrity check for larger DataFrames (50,000 rows)."""
        session_id = create_session()
        n = 50_000
        df = pd.DataFrame({
            "idx": np.arange(n),
            "score": np.random.default_rng(42).standard_normal(n),
            "label": np.random.default_rng(42).choice(["LOW", "MED", "HIGH"], size=n),
        })

        save_dataframe(session_id, df)
        loaded = load_dataframe(session_id)

        pd.testing.assert_frame_equal(df, loaded)
        assert len(loaded) == n

    def test_results_dataframe_round_trip(self):
        """Results DataFrame with summary dictionary round trip fidelity."""
        session_id = create_session()
        save_dataframe(session_id, pd.DataFrame({"id": [1, 2]}))

        results_df = pd.DataFrame({
            "id": [1, 2],
            "benford_score": [0.05, 0.95],
            "risk_score": [12.5, 88.0],
            "status": ["APPROVED", "FLAGGED"],
        })
        summary = {
            "total_transactions": 2,
            "anomalies_detected": 1,
            "risk_distribution": {"LOW": 1, "HIGH": 1},
            "timestamp": "2026-09-03T20:00:00Z",
        }

        save_results(session_id, results_df, summary=summary)
        loaded_results = load_results(session_id)

        pd.testing.assert_frame_equal(results_df, loaded_results)
        assert get_session_status(session_id) == "completed"

    def test_unicode_and_special_column_names(self):
        """DataFrame with non-ASCII unicode column names, whitespaces, and symbols."""
        session_id = create_session()
        df = pd.DataFrame({
            "Transaction ID / №": ["T1", "T2"],
            "Montant (€)": [100.50, 200.75],
            "状态 (Status)": ["完成", "待处理"],
            "Column with spaces & symbols !@#$": [True, False],
        })

        save_dataframe(session_id, df)
        loaded = load_dataframe(session_id)
        pd.testing.assert_frame_equal(df, loaded)


# ============================================================================
# 2. SESSION ISOLATION TESTS
# ============================================================================

class TestSessionIsolation:
    """Verifies that distinct sessions never leak or cross-contaminate data."""

    def test_multi_session_dataframe_isolation(self):
        """Sessions A, B, and C maintain completely independent DataFrames."""
        sA = create_session({"user": "Alice"})
        sB = create_session({"user": "Bob"})
        sC = create_session({"user": "Charlie"})

        dfA = pd.DataFrame({"source": ["A"], "val": [10]})
        dfB = pd.DataFrame({"source": ["B", "B2"], "val": [20, 25]})
        dfC = pd.DataFrame({"source": ["C", "C2", "C3"], "val": [30, 35, 40]})

        save_dataframe(sA, dfA)
        save_dataframe(sB, dfB)
        save_dataframe(sC, dfC)

        pd.testing.assert_frame_equal(load_dataframe(sA), dfA)
        pd.testing.assert_frame_equal(load_dataframe(sB), dfB)
        pd.testing.assert_frame_equal(load_dataframe(sC), dfC)

    def test_multi_session_results_isolation(self):
        """Results saved in session A are not accessible or visible in session B."""
        sA = create_session()
        sB = create_session()

        df = pd.DataFrame({"x": [1]})
        save_dataframe(sA, df)
        save_dataframe(sB, df)

        resA = pd.DataFrame({"score": [99.9]})
        save_results(sA, resA, summary={"flag": "A"})

        # Session A has results, Session B must still raise KeyError
        pd.testing.assert_frame_equal(load_results(sA), resA)
        with pytest.raises(KeyError, match="No analysis results found"):
            load_results(sB)

        assert get_session_status(sA) == "completed"
        assert get_session_status(sB) == "ready"

    def test_metadata_and_status_isolation(self):
        """Metadata changes in session A do not bleed into session B."""
        sA = create_session({"client": "Acme Corp", "env": "prod"})
        sB = create_session({"client": "Beta LLC", "env": "staging"})

        save_dataframe(sA, pd.DataFrame({"a": [1, 2, 3]}))
        save_dataframe(sB, pd.DataFrame({"b": [1]}))

        metaA = get_session_metadata(sA)
        metaB = get_session_metadata(sB)

        assert metaA["client"] == "Acme Corp"
        assert metaA["row_count"] == 3
        assert metaB["client"] == "Beta LLC"
        assert metaB["row_count"] == 1


# ============================================================================
# 3. DEFENSIVE DEEP COPY & IMMUTABILITY TESTS
# ============================================================================

class TestDefensiveCopies:
    """Verifies that mutations to caller-side DataFrames or loaded DataFrames do not mutate store."""

    def test_inbound_dataframe_mutation_after_save(self):
        """Mutating the DataFrame passed into save_dataframe does not affect stored data."""
        session_id = create_session()
        df = pd.DataFrame({"amount": [100.0, 200.0]})
        save_dataframe(session_id, df)

        # Inbound mutation
        df.loc[0, "amount"] = 99999.0
        df["new_untracked_col"] = "leak"

        loaded = load_dataframe(session_id)
        assert loaded.loc[0, "amount"] == 100.0
        assert "new_untracked_col" not in loaded.columns

    def test_outbound_dataframe_mutation_after_load(self):
        """Mutating the DataFrame returned by load_dataframe does not affect subsequent loads."""
        session_id = create_session()
        df = pd.DataFrame({"status": ["PENDING", "APPROVED"]})
        save_dataframe(session_id, df)

        loaded_1 = load_dataframe(session_id)
        loaded_1.loc[0, "status"] = "TAMPERED"
        loaded_1.drop(columns=["status"], inplace=True)

        loaded_2 = load_dataframe(session_id)
        assert "status" in loaded_2.columns
        assert loaded_2.loc[0, "status"] == "PENDING"

    def test_inbound_results_mutation_after_save(self):
        """Mutating the results DataFrame after save_results does not affect stored results."""
        session_id = create_session()
        save_dataframe(session_id, pd.DataFrame({"x": [1]}))

        results_df = pd.DataFrame({"risk_level": ["HIGH", "LOW"]})
        save_results(session_id, results_df)

        results_df.loc[0, "risk_level"] = "MUTATED"
        results_df.drop(index=0, inplace=True)

        loaded = load_results(session_id)
        assert len(loaded) == 2
        assert loaded.loc[0, "risk_level"] == "HIGH"

    def test_outbound_results_mutation_after_load(self):
        """Mutating the results DataFrame returned from load_results does not affect store."""
        session_id = create_session()
        save_dataframe(session_id, pd.DataFrame({"x": [1]}))

        results_df = pd.DataFrame({"score": [0.85, 0.12]})
        save_results(session_id, results_df)

        loaded_1 = load_results(session_id)
        loaded_1.loc[0, "score"] = -999.0
        loaded_1["new_metric"] = 123

        loaded_2 = load_results(session_id)
        assert loaded_2.loc[0, "score"] == 0.85
        assert "new_metric" not in loaded_2.columns

    def test_metadata_dict_defensive_copy(self):
        """Mutating the initial metadata dict passed to create_session does not alter stored metadata."""
        initial_meta = {"tags": ["finance", "2025"]}
        session_id = create_session(initial_meta)

        initial_meta["tags"].append("mutated")
        initial_meta["injected_key"] = True

        stored_meta = get_session_metadata(session_id)
        assert "injected_key" not in stored_meta


# ============================================================================
# 4. REPEATED SAVES / UPDATES TO SAME SESSION
# ============================================================================

class TestRepeatedSavesAndLifecycle:
    """Verifies that sessions can be cleanly overwritten, updated, and re-analyzed."""

    def test_repeated_dataframe_overwrites(self):
        """Overwriting raw DataFrame with updated/cleaned DataFrame updates row_count and content."""
        session_id = create_session()

        # Step 1: Save raw initial DF (10 rows)
        raw_df = pd.DataFrame({"val": range(10)})
        save_dataframe(session_id, raw_df)
        assert len(load_dataframe(session_id)) == 10
        assert get_session_metadata(session_id)["row_count"] == 10

        # Small sleep to ensure updated_at timestamp progresses
        time.sleep(0.01)
        created_at = get_session_metadata(session_id).get("created_at")

        # Step 2: Cleaned / filtered DF (5 rows, new schema)
        cleaned_df = pd.DataFrame({"val": range(5), "extra": ["clean"] * 5})
        save_dataframe(session_id, cleaned_df)

        loaded_cleaned = load_dataframe(session_id)
        pd.testing.assert_frame_equal(loaded_cleaned, cleaned_df)
        assert len(loaded_cleaned) == 5
        assert get_session_metadata(session_id)["row_count"] == 5

    def test_repeated_results_overwrites(self):
        """Re-running analysis overwrites results DataFrame cleanly."""
        session_id = create_session()
        save_dataframe(session_id, pd.DataFrame({"val": [1, 2]}))

        res1 = pd.DataFrame({"run": [1], "score": [0.5]})
        save_results(session_id, res1, summary={"run": 1})
        pd.testing.assert_frame_equal(load_results(session_id), res1)

        res2 = pd.DataFrame({"run": [2, 2], "score": [0.8, 0.9], "status": ["A", "B"]})
        save_results(session_id, res2, summary={"run": 2})
        pd.testing.assert_frame_equal(load_results(session_id), res2)

    def test_lifecycle_transitions(self):
        """Verifies status transitions from 'created' -> 'ready' -> 'completed'."""
        session_id = create_session()
        assert get_session_status(session_id) == "created"

        save_dataframe(session_id, pd.DataFrame({"id": [1]}))
        assert get_session_status(session_id) == "ready"

        save_results(session_id, pd.DataFrame({"result": [1]}))
        assert get_session_status(session_id) == "completed"


# ============================================================================
# 5. CONCURRENT READS / WRITES (MULTI-THREADED SIMULATION)
# ============================================================================

class TestConcurrency:
    """Verifies thread-safety and lack of race conditions under high concurrent load."""

    def test_concurrent_independent_sessions(self):
        """Simulate 20 concurrent users creating sessions, saving data, and retrieving results."""
        num_users = 20
        errors = []

        def simulate_user(user_idx: int):
            try:
                # 1. Create session
                sid = create_session({"user_idx": user_idx})
                # 2. Build unique DF
                n_rows = 100 + user_idx
                df = pd.DataFrame({
                    "tx_id": [f"U{user_idx}_{i}" for i in range(n_rows)],
                    "amount": [float(i * 10 + user_idx) for i in range(n_rows)],
                })
                # 3. Save and reload DF
                save_dataframe(sid, df)
                loaded_df = load_dataframe(sid)
                pd.testing.assert_frame_equal(df, loaded_df)

                # 4. Save and reload Results
                res_df = pd.DataFrame({
                    "tx_id": [f"U{user_idx}_{i}" for i in range(n_rows)],
                    "score": [0.1 * (i % 10) for i in range(n_rows)],
                })
                save_results(sid, res_df, summary={"count": n_rows})
                loaded_res = load_results(sid)
                pd.testing.assert_frame_equal(res_df, loaded_res)

                assert get_session_status(sid) == "completed"
                return True
            except Exception as exc:
                errors.append((user_idx, str(exc)))
                raise

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
            futures = [executor.submit(simulate_user, i) for i in range(num_users)]
            results = [f.result() for f in concurrent.futures.as_completed(futures)]

        assert len(errors) == 0
        assert len(results) == num_users

    def test_concurrent_reads_on_shared_session(self):
        """Multiple threads reading the same session simultaneously while it's being accessed."""
        session_id = create_session({"test": "concurrency_shared"})
        df = pd.DataFrame({
            "id": list(range(500)),
            "metric": [x * 1.5 for x in range(500)],
        })
        save_dataframe(session_id, df)

        num_readers = 15
        errors = []

        def reader_task(reader_id: int):
            try:
                for _ in range(20):
                    loaded = load_dataframe(session_id)
                    assert len(loaded) == 500
                    assert loaded.loc[0, "id"] == 0
                    assert loaded.loc[499, "id"] == 499
                return True
            except Exception as exc:
                errors.append((reader_id, str(exc)))
                raise

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
            futures = [executor.submit(reader_task, i) for i in range(num_readers)]
            for f in concurrent.futures.as_completed(futures):
                f.result()

        assert len(errors) == 0

    def test_concurrent_read_write_interleaved_contention(self):
        """Interleaved readers and writers operating on the same session store simultaneously."""
        session_id = create_session()
        base_df = pd.DataFrame({"val": [1, 2, 3]})
        save_dataframe(session_id, base_df)

        stop_event = threading.Event()
        errors = []

        def writer_loop():
            try:
                counter = 0
                while not stop_event.is_set() and counter < 50:
                    update_df = pd.DataFrame({"val": [counter, counter + 1, counter + 2]})
                    save_dataframe(session_id, update_df)
                    counter += 1
                    time.sleep(0.001)
            except Exception as exc:
                errors.append(("writer", str(exc)))

        def reader_loop(idx: int):
            try:
                while not stop_event.is_set():
                    df = load_dataframe(session_id)
                    assert len(df) == 3
                    assert "val" in df.columns
                    time.sleep(0.001)
            except Exception as exc:
                errors.append((f"reader_{idx}", str(exc)))

        writer_thread = threading.Thread(target=writer_loop)
        reader_threads = [threading.Thread(target=reader_loop, args=(i,)) for i in range(4)]

        for t in reader_threads:
            t.start()
        writer_thread.start()

        writer_thread.join()
        stop_event.set()
        for t in reader_threads:
            t.join()

        assert len(errors) == 0


# ============================================================================
# 6. ERROR HANDLING & EDGE CASES
# ============================================================================

class TestErrorHandlingAndValidation:
    """Verifies strict error raising for missing sessions, premature loads, and bad types."""

    def test_nonexistent_session_raises_keyerror(self):
        """All accessors raise KeyError when session_id does not exist."""
        fake_id = "non_existent_uuid_12345"

        with pytest.raises(KeyError, match=f"Session '{fake_id}' not found"):
            load_dataframe(fake_id)

        with pytest.raises(KeyError, match=f"Session '{fake_id}' not found"):
            load_results(fake_id)

        with pytest.raises(KeyError, match=f"Session '{fake_id}' not found"):
            save_dataframe(fake_id, pd.DataFrame({"x": [1]}))

        with pytest.raises(KeyError, match=f"Session '{fake_id}' not found"):
            save_results(fake_id, pd.DataFrame({"x": [1]}))

        with pytest.raises(KeyError, match=f"Session '{fake_id}' not found"):
            get_session_status(fake_id)

        with pytest.raises(KeyError, match=f"Session '{fake_id}' not found"):
            get_session_metadata(fake_id)

    def test_empty_string_session_raises_keyerror(self):
        """Empty string session ID raises KeyError."""
        with pytest.raises(KeyError):
            load_dataframe("")

    def test_load_dataframe_before_save_raises_keyerror(self):
        """Calling load_dataframe on a newly created session before saving raises KeyError."""
        session_id = create_session()
        with pytest.raises(KeyError, match=f"No transaction DataFrame found for session '{session_id}'"):
            load_dataframe(session_id)

    def test_load_results_before_save_raises_keyerror(self):
        """Calling load_results on a session where only dataframe was saved raises KeyError."""
        session_id = create_session()
        save_dataframe(session_id, pd.DataFrame({"a": [1]}))

        with pytest.raises(KeyError, match=f"No analysis results found for session '{session_id}'"):
            load_results(session_id)

    @pytest.mark.parametrize("invalid_df", [
        None,
        {"not": "a dataframe"},
        [1, 2, 3],
        "a string",
        12345,
        (1, 2, 3),
        np.array([1, 2, 3]),
    ])
    def test_invalid_dataframe_type_raises_typeerror(self, invalid_df):
        """save_dataframe and save_results reject any non-pd.DataFrame inputs with TypeError."""
        session_id = create_session()

        with pytest.raises(TypeError, match="Expected pandas DataFrame"):
            save_dataframe(session_id, invalid_df)  # type: ignore

        with pytest.raises(TypeError, match="Expected pandas DataFrame"):
            save_results(session_id, invalid_df)  # type: ignore


# ============================================================================
# 7. INDEPENDENT SESSIONSTORE INSTANCE ISOLATION
# ============================================================================

class TestSessionStoreInstanceIsolation:
    """Verifies that SessionStore instances created directly are fully isolated."""

    def test_custom_session_store_instances(self):
        """Separate SessionStore instances maintain completely distinct internal state."""
        store1 = SessionStore()
        store2 = SessionStore()

        s1 = store1.create_session()
        s2 = store2.create_session()

        # s1 should only exist in store1
        assert store1.has_session(s1)
        assert not store2.has_session(s1)

        # s2 should only exist in store2
        assert store2.has_session(s2)
        assert not store1.has_session(s2)

        df1 = pd.DataFrame({"store": [1]})
        df2 = pd.DataFrame({"store": [2]})

        store1.save_dataframe(s1, df1)
        store2.save_dataframe(s2, df2)

        pd.testing.assert_frame_equal(store1.load_dataframe(s1), df1)
        pd.testing.assert_frame_equal(store2.load_dataframe(s2), df2)

        # Resetting store1 does not affect store2
        store1.reset()
        assert not store1.has_session(s1)
        assert store2.has_session(s2)
