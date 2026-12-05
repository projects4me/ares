"""Picking the subjects Clio asks Mnemosyne about (pure)."""

from app.services.clio_subjects import extract_subjects


def test_code_spans_come_first_then_capitalised_names():
    subjects = extract_subjects(title="Notes on Billing", instruction="Explain how `isDeleted` hides a Contact",
                                selection_html="<p>The <code>model:Workspace</code> table.</p>")
    assert subjects == ["isDeleted", "model:Workspace", "Contact", "Billing"]


def test_simple_plurals_are_singularised_and_kept_once():
    subjects = extract_subjects(instruction="List the Workspaces, the Categories and each Workspace's Status",
                                headings=["About `Users` and Addresses", "Analysis"])
    assert subjects == ["User", "Workspace", "Category", "Status", "Address"]


def test_sentence_starts_and_common_words_are_not_names_but_camel_case_is():
    subjects = extract_subjects(instruction="Write a summary. Then add a note. ProjectMember rows matter.")
    assert subjects == ["ProjectMember"]


def test_selection_html_is_read_as_text_with_entities_and_blocks():
    subjects = extract_subjects(selection_html="<p>Owner &amp; Team</p><ul><li>Rules for <code>is_deleted</code>"
                                               "</li></ul><p>Sprint</p>")
    assert subjects == ["is_deleted", "Team"]


def test_limit_and_empty_input():
    assert extract_subjects(instruction="Compare `a1`, `b2`, `c3` and `d4`", limit=3) == ["a1", "b2", "c3"]
    assert extract_subjects() == []
