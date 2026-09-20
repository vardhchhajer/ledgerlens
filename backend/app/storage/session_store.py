"""
Functions 21–25: In-Memory Session Storage & Result Persistence

Provides thread-safe, session-isolated storage for raw/cleaned DataFrames,
analysis results, and audit session lifecycle states.
"""
from datetime import datetime, timezone
import copy
import io
import json
import threading
from typing import Any, Dict, Optional
import uuid
import pandas as pd

from backend.app.storage.database import connect, initialize_database


class SessionStore:
    """
    Thread-safe in-memory session repository.
    Ensures complete isolation between sessions and defensive deep copying
    to prevent accidental mutation across application layers.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: Dict[str, Dict[str, Any]] = {}
        initialize_database()
        self._restore_sessions()

    @staticmethod
    def _frame_to_json(frame: Optional[pd.DataFrame]) -> Optional[str]:
        return frame.to_json(orient="split", date_format="iso") if frame is not None else None

    @staticmethod
    def _frame_from_json(payload: Optional[str]) -> Optional[pd.DataFrame]:
        if not payload:
            return None
        frame = pd.read_json(io.StringIO(payload), orient="split")
        for column in ("entry_date", "posting_timestamp"):
            if column in frame.columns:
                parsed = pd.to_datetime(frame[column], errors="coerce")
                if parsed.notna().any():
                    frame[column] = parsed
        return frame

    def _restore_sessions(self) -> None:
        with connect() as connection:
            rows = connection.execute("SELECT payload_json FROM audit_sessions").fetchall()
        for row in rows:
            payload = json.loads(row["payload_json"])
            payload["dataframe"] = self._frame_from_json(payload.pop("dataframe_json", None))
            payload["results_df"] = self._frame_from_json(payload.pop("results_json", None))
            self._sessions[payload["session_id"]] = payload

    def _persist_locked(self, session_id: str) -> None:
        session = self._sessions[session_id]
        payload = {key: value for key, value in session.items() if key not in {"dataframe", "results_df"}}
        payload["dataframe_json"] = self._frame_to_json(session["dataframe"])
        payload["results_json"] = self._frame_to_json(session["results_df"])
        encoded = json.dumps(payload, default=str, separators=(",", ":"))
        with connect() as connection:
            connection.execute(
                "INSERT INTO audit_sessions(session_id, owner_email, payload_json, updated_at) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(session_id) DO UPDATE SET owner_email=excluded.owner_email, payload_json=excluded.payload_json, updated_at=excluded.updated_at",
                (session_id, session.get("owner_email"), encoded, session["updated_at"]),
            )

    def _ensure_access_locked(self, session_id: str) -> None:
        # Audit environments are intentionally shared across authenticated
        # accounts in this local deployment. Authentication controls entry to
        # the app, but it does not restrict access by environment owner.
        return None

    def create_session(self, metadata: Optional[Dict[str, Any]] = None, owner_email: Optional[str] = None) -> str:
        """
        Generate a unique, URL-safe session ID and initialize session state.

        Parameters
        ----------
        metadata : dict, optional
            Initial metadata (e.g. source filename, format, timestamp).

        Returns
        -------
        str
            Unique session ID string.
        """
        if metadata is not None and not isinstance(metadata, dict):
            raise TypeError(f"Expected metadata to be dict or None, got {type(metadata).__name__}")

        copied_metadata = copy.deepcopy(metadata) if metadata is not None else {}

        now_iso = datetime.now(timezone.utc).isoformat()

        with self._lock:
            while True:
                session_id = uuid.uuid4().hex
                if session_id not in self._sessions:
                    break
            self._sessions[session_id] = {
                "session_id": session_id,
                "owner_email": owner_email,
                "status": "created",
                "created_at": now_iso,
                "updated_at": now_iso,
                "metadata": copied_metadata,
                "dataframe": None,
                "results_df": None,
                "summary": {},
                "investigations": {},
                "activity": [],
            }
            self._persist_locked(session_id)
        return session_id

    def has_session(self, session_id: str) -> bool:
        """Check if a session ID exists."""
        with self._lock:
            return session_id in self._sessions

    def get_status(self, session_id: str) -> str:
        """Get current status string of a session."""
        with self._lock:
            if session_id not in self._sessions:
                raise KeyError(f"Session '{session_id}' not found.")
            self._ensure_access_locked(session_id)
            return str(self._sessions[session_id]["status"])

    def set_status(self, session_id: str, status: str) -> None:
        """Update status string of a session."""
        with self._lock:
            if session_id not in self._sessions:
                raise KeyError(f"Session '{session_id}' not found.")
            self._ensure_access_locked(session_id)
            self._sessions[session_id]["status"] = status
            self._sessions[session_id]["updated_at"] = datetime.now(timezone.utc).isoformat()
            self._persist_locked(session_id)

    def get_metadata(self, session_id: str) -> Dict[str, Any]:
        """Retrieve metadata copy for a session."""
        with self._lock:
            if session_id not in self._sessions:
                raise KeyError(f"Session '{session_id}' not found.")
            self._ensure_access_locked(session_id)
            return dict(self._sessions[session_id]["metadata"])

    def update_metadata(self, session_id: str, updates: Dict[str, Any]) -> None:
        """Merge updates into session metadata."""
        with self._lock:
            if session_id not in self._sessions:
                raise KeyError(f"Session '{session_id}' not found.")
            self._ensure_access_locked(session_id)
            self._sessions[session_id]["metadata"].update(updates)
            self._sessions[session_id]["updated_at"] = datetime.now(timezone.utc).isoformat()
            self._persist_locked(session_id)

    def save_dataframe(self, session_id: str, df: pd.DataFrame) -> None:
        """
        Store a defensive deep copy of the transaction DataFrame.

        Parameters
        ----------
        session_id : str
            Target session ID.
        df : pd.DataFrame
            Transaction DataFrame to store.

        Raises
        ------
        KeyError
            If session_id does not exist.
        TypeError
            If df is not a pandas DataFrame.
        """
        if not isinstance(session_id, str):
            raise TypeError(f"Expected session_id to be str, got {type(session_id).__name__}")
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"Expected pandas DataFrame, got {type(df).__name__}")

        with self._lock:
            if session_id not in self._sessions:
                raise KeyError(f"Session '{session_id}' not found.")
            self._ensure_access_locked(session_id)
            self._sessions[session_id]["dataframe"] = df.copy(deep=True)
            self._sessions[session_id]["metadata"]["row_count"] = len(df)
            self._sessions[session_id]["status"] = "ready"
            self._sessions[session_id]["results_df"] = None
            self._sessions[session_id]["summary"] = {}
            self._sessions[session_id]["updated_at"] = datetime.now(timezone.utc).isoformat()
            self._persist_locked(session_id)

    def load_dataframe(self, session_id: str) -> pd.DataFrame:
        """
        Retrieve a defensive deep copy of the stored transaction DataFrame.

        Parameters
        ----------
        session_id : str
            Target session ID.

        Returns
        -------
        pd.DataFrame
            Deep copy of the stored DataFrame.

        Raises
        ------
        KeyError
            If session_id does not exist or if no DataFrame has been saved yet.
        """
        with self._lock:
            if session_id not in self._sessions:
                raise KeyError(f"Session '{session_id}' not found.")
            self._ensure_access_locked(session_id)
            stored_df = self._sessions[session_id]["dataframe"]
            if stored_df is None:
                raise KeyError(f"No transaction DataFrame found for session '{session_id}'.")
            return stored_df.copy(deep=True)

    def save_results(
        self,
        session_id: str,
        results_df: pd.DataFrame,
        summary: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Store a defensive deep copy of analysis results and summary metrics.

        Parameters
        ----------
        session_id : str
            Target session ID.
        results_df : pd.DataFrame
            DataFrame containing final enriched audit results.
        summary : dict, optional
            Aggregate metrics summary.

        Raises
        ------
        KeyError
            If session_id does not exist.
        TypeError
            If results_df is not a pandas DataFrame.
        """
        if not isinstance(session_id, str):
            raise TypeError(f"Expected session_id to be str, got {type(session_id).__name__}")
        if not isinstance(results_df, pd.DataFrame):
            raise TypeError(f"Expected pandas DataFrame, got {type(results_df).__name__}")
        if summary is not None and not isinstance(summary, dict):
            raise TypeError(f"Expected summary to be dict or None, got {type(summary).__name__}")

        copied_summary = copy.deepcopy(summary) if summary is not None else {}

        with self._lock:
            if session_id not in self._sessions:
                raise KeyError(f"Session '{session_id}' not found.")
            self._ensure_access_locked(session_id)
            self._sessions[session_id]["results_df"] = results_df.copy(deep=True)
            self._sessions[session_id]["summary"] = copied_summary
            self._sessions[session_id]["status"] = "completed"
            self._sessions[session_id]["updated_at"] = datetime.now(timezone.utc).isoformat()
            self._persist_locked(session_id)

    def load_results(self, session_id: str) -> pd.DataFrame:
        """
        Retrieve a defensive deep copy of the stored analysis results.

        Parameters
        ----------
        session_id : str
            Target session ID.

        Returns
        -------
        pd.DataFrame
            Deep copy of the analysis results DataFrame.

        Raises
        ------
        KeyError
            If session_id does not exist or if results have not been generated yet.
        """
        if not isinstance(session_id, str):
            raise TypeError(f"Expected session_id to be str, got {type(session_id).__name__}")

        with self._lock:
            if session_id not in self._sessions:
                raise KeyError(f"Session '{session_id}' not found.")
            self._ensure_access_locked(session_id)
            results = self._sessions[session_id]["results_df"]
            if results is None:
                raise KeyError(f"No analysis results found for session '{session_id}'.")
            return results.copy(deep=True)

    def load_summary(self, session_id: str) -> Dict[str, Any]:
        """Retrieve a copy of the summary dictionary for a session."""
        with self._lock:
            if session_id not in self._sessions:
                raise KeyError(f"Session '{session_id}' not found.")
            self._ensure_access_locked(session_id)
            return dict(self._sessions[session_id].get("summary", {}))

    def list_investigations(self, session_id: str) -> list[Dict[str, Any]]:
        """Return session-scoped review records and their append-only activity."""
        with self._lock:
            if session_id not in self._sessions:
                raise KeyError(f"Session '{session_id}' not found.")
            records = self._sessions[session_id]["investigations"].values()
            return copy.deepcopy(sorted(records, key=lambda item: item["updated_at"], reverse=True))

    def get_investigation(self, session_id: str, transaction_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            if session_id not in self._sessions:
                raise KeyError(f"Session '{session_id}' not found.")
            record = self._sessions[session_id]["investigations"].get(transaction_id)
            return copy.deepcopy(record) if record else None

    def update_investigation(
        self, session_id: str, transaction_id: str, review_status: str, reviewer: Optional[str] = None
    ) -> Dict[str, Any]:
        """Set a review state and record who made the change, when supplied."""
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            if session_id not in self._sessions:
                raise KeyError(f"Session '{session_id}' not found.")
            record = self._sessions[session_id]["investigations"].setdefault(transaction_id, {
                "transaction_id": transaction_id,
                "review_status": "OPEN",
                "reviewer": None,
                "notes": [],
                "activity": [],
                "created_at": now,
                "updated_at": now,
            })
            record["review_status"] = review_status
            if reviewer:
                record["reviewer"] = reviewer
            record["updated_at"] = now
            event = {"action": "status_changed", "review_status": review_status, "reviewer": reviewer, "timestamp": now}
            record["activity"].append(event)
            self._sessions[session_id]["activity"].append({"transaction_id": transaction_id, **event})
            self._sessions[session_id]["updated_at"] = now
            self._persist_locked(session_id)
            return copy.deepcopy(record)

    def add_investigation_note(
        self, session_id: str, transaction_id: str, text: str, author: Optional[str] = None
    ) -> Dict[str, Any]:
        """Append a review note without modifying prior reviewer evidence."""
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            if session_id not in self._sessions:
                raise KeyError(f"Session '{session_id}' not found.")
            record = self._sessions[session_id]["investigations"].setdefault(transaction_id, {
                "transaction_id": transaction_id,
                "review_status": "OPEN",
                "reviewer": None,
                "notes": [],
                "activity": [],
                "created_at": now,
                "updated_at": now,
            })
            note = {"text": text, "author": author, "timestamp": now}
            record["notes"].append(note)
            record["activity"].append({"action": "note_added", **note})
            self._sessions[session_id]["activity"].append({"transaction_id": transaction_id, "action": "note_added", **note})
            record["updated_at"] = now
            self._sessions[session_id]["updated_at"] = now
            self._persist_locked(session_id)
            return copy.deepcopy(record)

    def assert_access(self, session_id: str, owner_email: Optional[str]) -> None:
        """Confirm that an environment exists; ownership is not restricted."""
        with self._lock:
            if session_id not in self._sessions:
                raise KeyError(f"Session '{session_id}' not found.")

    def list_sessions(self, owner_email: Optional[str]) -> list[Dict[str, Any]]:
        with self._lock:
            records = []
            for session in self._sessions.values():
                records.append({
                    "session_id": session["session_id"],
                    "name": session["metadata"].get("environment_name", "Untitled audit"),
                    "status": session["status"],
                    "row_count": int(session["metadata"].get("row_count", 0)),
                    "created_at": session["created_at"],
                    "updated_at": session["updated_at"],
                })
            return sorted(records, key=lambda item: item["updated_at"], reverse=True)

    def reset(self) -> None:
        """Clear all active sessions (used primarily in test fixtures)."""
        with self._lock:
            self._sessions.clear()
            with connect() as connection:
                connection.execute("DELETE FROM audit_sessions")


# Default singleton instance used across application routers and services
DEFAULT_STORE = SessionStore()


def create_session(metadata: Optional[Dict[str, Any]] = None, owner_email: Optional[str] = None) -> str:
    """Function 21: Create a new session in default store."""
    return DEFAULT_STORE.create_session(metadata, owner_email)


def save_dataframe(session_id: str, df: pd.DataFrame) -> None:
    """Function 22: Save transaction DataFrame in default store."""
    DEFAULT_STORE.save_dataframe(session_id, df)


def load_dataframe(session_id: str) -> pd.DataFrame:
    """Function 23: Load transaction DataFrame from default store."""
    return DEFAULT_STORE.load_dataframe(session_id)


def save_results(
    session_id: str,
    results_df: pd.DataFrame,
    summary: Optional[Dict[str, Any]] = None,
) -> None:
    """Function 24: Save analysis results DataFrame in default store."""
    DEFAULT_STORE.save_results(session_id, results_df, summary)


def load_results(session_id: str) -> pd.DataFrame:
    """Function 25: Load analysis results DataFrame from default store."""
    return DEFAULT_STORE.load_results(session_id)


def get_session_status(session_id: str) -> str:
    """Helper to check session lifecycle status."""
    return DEFAULT_STORE.get_status(session_id)


def set_session_status(session_id: str, status: str) -> None:
    """Helper to update session lifecycle status."""
    DEFAULT_STORE.set_status(session_id, status)


def get_session_metadata(session_id: str) -> Dict[str, Any]:
    """Helper to retrieve session metadata."""
    return DEFAULT_STORE.get_metadata(session_id)


def update_session_metadata(session_id: str, updates: Dict[str, Any]) -> None:
    DEFAULT_STORE.update_metadata(session_id, updates)


def assert_session_access(session_id: str, owner_email: Optional[str]) -> None:
    DEFAULT_STORE.assert_access(session_id, owner_email)


def list_sessions(owner_email: Optional[str]) -> list[Dict[str, Any]]:
    return DEFAULT_STORE.list_sessions(owner_email)


def list_investigations(session_id: str) -> list[Dict[str, Any]]:
    """List investigation records for a session."""
    return DEFAULT_STORE.list_investigations(session_id)


def get_investigation(session_id: str, transaction_id: str) -> Optional[Dict[str, Any]]:
    """Get an investigation record when one has been opened."""
    return DEFAULT_STORE.get_investigation(session_id, transaction_id)


def update_investigation(
    session_id: str, transaction_id: str, review_status: str, reviewer: Optional[str] = None
) -> Dict[str, Any]:
    """Set a transaction review status."""
    return DEFAULT_STORE.update_investigation(session_id, transaction_id, review_status, reviewer)


def add_investigation_note(
    session_id: str, transaction_id: str, text: str, author: Optional[str] = None
) -> Dict[str, Any]:
    """Add a transaction investigation note."""
    return DEFAULT_STORE.add_investigation_note(session_id, transaction_id, text, author)


def reset_session_store() -> None:
    """Helper to reset session store state."""
    DEFAULT_STORE.reset()


clear_store = reset_session_store
