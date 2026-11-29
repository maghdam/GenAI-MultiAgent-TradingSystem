"""Optional local desktop inbox for authenticated MCP research proposals.

Only the local window's explicit confirmation callback can approve/save.
There is no network approval route. This is not an OS security boundary
against a process already able to execute arbitrary code as the operator.
"""
from __future__ import annotations

import os
import threading
import unicodedata
from dataclasses import dataclass

from backend import chatgpt_draft_proposal_mcp as gateway
from backend.services import studio_draft_approval as approvals
from backend.services import studio_draft_create as drafts


@dataclass(frozen=True)
class PendingReview:
    request_id: str
    candidate: drafts.DraftCandidate
    expires_at_epoch: int


class ReviewInbox:
    """One immutable candidate in RAM, never a source file or source DB row."""

    def __init__(self):
        self._lock = threading.Lock()
        self._pending: PendingReview | None = None
        self._closed = False

    def _prune(self):
        if self._pending and self._pending.expires_at_epoch <= approvals._now():
            self._pending = None

    def submit(self, strategy: str, source: str) -> dict:
        """The only callback reachable from the authenticated proposal tool."""
        try:
            candidate = drafts.prepare_candidate(strategy, source)
            canonical = candidate.canonical_bytes.decode("utf-8")
            # Prevent hidden control/bidi characters in the human review text.
            if any(unicodedata.category(ch).startswith("C") and ch not in "\n\t"
                   for ch in canonical):
                raise ValueError("source_display_controls")
            with self._lock:
                self._prune()
                if self._closed:
                    raise ValueError("review_window_closed")
                if self._pending is not None:
                    raise ValueError("review_window_busy")
                receipt = approvals.request_draft_approval(candidate.name, canonical)
                self._pending = PendingReview(
                    receipt["request_id"], candidate, receipt["expires_at_epoch"]
                )
                return {**receipt, "warning": (
                    "Pending local desktop review. No save or execution. "
                    "Operator must review and confirm in the independent window."
                )}
        except (drafts.DraftCreateError, approvals.DraftApprovalError) as exc:
            raise ValueError(exc.code) from None

    def current(self) -> PendingReview | None:
        with self._lock:
            self._prune()
            return self._pending

    def discard(self, displayed: PendingReview):
        with self._lock:
            if self._pending is displayed:
                self._pending = None

    def close(self):
        with self._lock:
            self._closed = True
            self._pending = None

    def save_reviewed(self, displayed: PendingReview) -> dict:
        """Local GUI callback ONLY, after actual human confirmation.

        Never expose this method as a tool or interpret chat as confirmation.
        Require identity of the exact immutable snapshot shown to the human.
        """
        with self._lock:
            self._prune()
            if self._closed or self._pending is None or self._pending is not displayed:
                raise approvals.DraftApprovalError("review_no_longer_pending")
            self._pending = None  # never retry automatically
            candidate = displayed.candidate
            approvals._approve_reviewed_candidate(displayed.request_id, candidate)
            return drafts.create_from_approved_local_request(
                displayed.request_id, candidate.name, candidate.canonical_bytes.decode("utf-8")
            )


def main(*, enable_cached_backtests=False):
    """Run on the operator's Windows desktop, not from a model's shell."""
    if os.environ.get("TRADEAGENT_ENABLE_DRAFT_PROPOSALS") != "1":
        raise SystemExit("BLOCKED: proposal_mcp_not_opted_in")
    try:
        token = gateway._validate_token(os.environ.get("TRADEAGENT_PROPOSAL_MCP_TOKEN"))
    except ValueError:
        raise SystemExit("BLOCKED: proposal_mcp_token_unavailable") from None

    import tkinter as tk
    from tkinter import messagebox, ttk
    from tkinter.scrolledtext import ScrolledText

    import uvicorn

    root = tk.Tk()
    root.title("TradeAgent — local research draft review")
    root.geometry("900x650")
    inbox = ReviewInbox()
    server = uvicorn.Server(uvicorn.Config(
        gateway.create_app(token, proposal_handler=inbox.submit,
                           enable_cached_backtests=enable_cached_backtests),
        host="127.0.0.1", port=8766, log_level="warning", access_log=False,
    ))
    worker = threading.Thread(target=server.run, daemon=True)
    ready_label = ("Authenticated proposal + cached research gateway ready"
                   if enable_cached_backtests else "Authenticated localhost gateway ready")
    heading = tk.StringVar(value="Starting local proposal gateway…")
    detail = tk.StringVar(value="Waiting for a proposal. Nothing will be saved automatically.")
    reviewed = tk.BooleanVar(value=False)
    ttk.Label(root, textvariable=heading, padding=10).pack(fill="x")
    ttk.Label(root, textvariable=detail, padding=10, wraplength=850).pack(fill="x")
    text = ScrolledText(root, wrap="char", font=("Consolas", 11), state="disabled")
    text.pack(fill="both", expand=True, padx=10, pady=8)
    displayed = None

    def refresh_buttons(*_):
        save.configure(state="normal" if displayed is not None and reviewed.get() else "disabled")
        discard.configure(state="normal" if displayed is not None else "disabled")

    def render(item):
        nonlocal displayed
        displayed = item
        reviewed.set(False)
        text.configure(state="normal")
        text.delete("1.0", "end")
        if item:
            candidate = item.candidate
            detail.set(f"NEW draft: {candidate.name}\nSHA256: {candidate.source_sha256}\n"
                       f"Request: {item.request_id}\nReview all source. No execution or trading.")
            text.insert("1.0", candidate.canonical_bytes.decode("utf-8"))
            text.yview_moveto(0)
        else:
            detail.set("No pending proposal. Nothing will be saved automatically.")
        text.configure(state="disabled")
        refresh_buttons()

    def poll():
        heading.set(ready_label if server.started and worker.is_alive()
                    else "Gateway unavailable" if not worker.is_alive() else "Starting gateway…")
        item = inbox.current()
        if item is not displayed:
            render(item)
        root.after(300, poll)

    def on_save():
        item = displayed
        if item is None or not reviewed.get():
            return
        if not messagebox.askyesno(
            "Confirm create-only save",
            f"Save exactly this reviewed NEW draft: {item.candidate.name}?\n"
            "No overwrite, execution, backtest or trade.",
            default="no", parent=root,
        ):
            return
        try:
            result = inbox.save_reviewed(item)
        except (approvals.DraftApprovalError, drafts.DraftCreateError) as exc:
            messagebox.showerror("Save blocked", exc.code, parent=root)
        else:
            messagebox.showinfo("Draft saved", f"{result['strategy']} — version 1, draft only.", parent=root)
        render(inbox.current())

    def on_discard():
        if displayed is not None:
            inbox.discard(displayed)
            render(inbox.current())

    def on_close():
        inbox.close()
        server.should_exit = True
        root.destroy()

    ttk.Checkbutton(root, text="I independently reviewed the entire displayed source",
                    variable=reviewed, command=refresh_buttons).pack(anchor="w", padx=10)
    buttons = ttk.Frame(root, padding=10)
    buttons.pack(fill="x")
    save = ttk.Button(buttons, text="Approve and save NEW draft", command=on_save, state="disabled")
    save.pack(side="left")
    discard = ttk.Button(buttons, text="Discard proposal", command=on_discard, state="disabled")
    discard.pack(side="left", padx=8)
    root.protocol("WM_DELETE_WINDOW", on_close)
    worker.start()
    try:
        poll()
        root.mainloop()
    finally:
        inbox.close()
        server.should_exit = True
        worker.join(timeout=5)


if __name__ == "__main__":
    main()
