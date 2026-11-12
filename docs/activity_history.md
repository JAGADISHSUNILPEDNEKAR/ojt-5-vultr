# Activity history

**Status:** shipped. Built 2026-10-04.
**What it is:** an append-only record of what was done in an account.
**What it is not:** a compliance audit trail. See §2 before describing it as one.

---

## 1. Why it was built now

The application had reached the point where it stores pathology results,
molecular markers, treatment history and RANO criteria, with no record of who
entered or changed any of it. Three separate forms warn users away from entering
identifiers *because* that infrastructure did not exist. Every increment that
added clinical data made that gap more load-bearing.

## 2. What it is not, and why the name matters

The roadmap called this an "audit trail". It is not one, and it is not named one
anywhere in the product.

An audit trail's purpose is **review by someone other than the actor**, with
resistance to tampering. This has neither:

- **Owner-scoped.** The only person who can read an event is the person it
  records. There are no roles, so there is no reviewer.
- **Operator-controlled storage.** Events live in the same SQLite database the
  operator owns and can edit directly.
- **No tamper detection.** Nothing signs or chains the rows.

So it is called an **activity history**, and `scope_note` on every API response
says all three limitations in full. The frontend renders that note verbatim
rather than paraphrasing it into something softer, and a test asserts the page
uses the phrase "audit trail" exactly once — in the backend's own disclaimer.

What it *is* genuinely good for: reconstructing how a record got to its current
state, noticing that a study date was corrected twice, and seeing when data left
the application.

## 3. Three rules in the implementation

**Append only.** There is no update and no delete path, not even for the owner. A
log that can be rewritten records nothing. A test asserts that `POST`, `PUT`,
`PATCH` and `DELETE` on `/api/v1/activity` are all unrouted.

**Events outlive their entities.** `entity_id` is a plain string, deliberately
**not** a foreign key. The single most valuable thing this table can say is who
deleted something, and a cascade would erase exactly that record along with the
row it describes. Two tests cover it: deleting a case leaves both its creation
and its deletion events; deleting a subject leaves its pathology history.

**Field names, never values.** A write records which fields it touched. Copying
the values would duplicate clinical data into a second table that nothing else
protects, and the useful question is "who changed the IDH status" — the record
itself answers "to what". A test asserts the recorded event for a pathology write
contains the field names and not the value `wildtype`.

## 4. Ordering is by sequence, not timestamp

The first implementation ordered by `occurred_at` with the event id as a
tiebreaker, and the ordering tests failed: several events recorded in one
transaction share a timestamp to the second, so the feed fell back to comparing
random UUIDs.

The table therefore has a monotonic `sequence` as its primary key, and the feed
orders by it. That also gives the table a **weak** tamper-evidence property — a
gap means a row was removed — though only a weak one, since the operator controls
the database and could renumber. The sequence is exposed in the API and shown in
the UI so the ordering is inspectable rather than assumed.

## 5. What is recorded

A controlled vocabulary, in `app/services/activity.py`. An unknown action is
logged and dropped rather than written, so the feed cannot fill with one-off
spellings of the same event.

| Group | Actions |
|---|---|
| Cases | `case.created`, `case.deleted`, `case.timepoint_assigned`, `case.analysis_started` |
| Subjects | `subject.created`, `subject.updated`, `subject.deleted` |
| Clinical records | `pathology.recorded`, `pathology.deleted`, `clinical_context.recorded`, `clinical_context.deleted`, `rano.recorded` |
| Treatment | `treatment.added`, `treatment.updated`, `treatment.deleted` |
| Exports | `export.measurements_csv`, `export.segmentation`, `export.capture`, `export.report_pdf`, `export.tumor_board_packet` |

`export.tumor_board_packet` is recorded only after a packet PDF has been
assembled. The detail names the de-identification profile (`packet-v1`), the
capture count and the result ids. It does not copy a subject label, an account
name, an email address or a filename. A failed assembly does not record an export.

**Exports are recorded because an export is the moment data leaves the
application** — the event most worth having a record of. Only the *attachment*
form of a segmentation download counts: the viewer streams the same file inline
on every slice change and would otherwise flood the feed. A test pins that
distinction.

**Recording never fails the caller.** `ActivityService.record` catches
everything: a dropped event must not fail a deletion, an export or a save. A
failure is logged and the caller continues.

## 6. What would have to change to make it an audit trail

In rough order of dependency:

1. **Roles.** An administrator who can read other users' events. Without a
   reviewer, there is no accountability — this is the blocking item.
2. **Append-only storage.** A separate write-only destination, or hash-chained
   rows, so the operator cannot silently edit history.
3. **Read events.** `case.viewed` and `result.viewed`, which are not recorded
   today. The roadmap's "who viewed what" is the half of this that is missing;
   writes and exports are covered, reads are not.
4. **Retention and export** of the log itself, separate from the data it
   describes.

Until at least (1) and (2), the honest name is the one in use.
