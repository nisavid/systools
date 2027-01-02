# Issue tracker: GitHub

Issues and specs for this repository live in `nisavid/systools` GitHub Issues.
Use the configured GitHub CLI wrapper when available, otherwise `gh`. Specify
`nisavid/systools` explicitly for repository-scoped operations.

## Issue lifecycle

Search for an existing issue before creating one. New requests enter with
`needs-triage`; use the role definitions in `triage-labels.md` for transitions.
Leave future work unassigned. When claiming active work, assign the issue to
the driving developer; this repository's maintainer account is `nisavid`.
Read the issue and relevant comments before changing it. Publish specs as
issues and link supporting evidence with repository-relative paths or public
URLs. Close an issue as completed only when its stated completion criteria are
met.

**PRs as a request surface: no.**

## Linear statuses

The status says what is true now. Set it from the facts, not from what the plan was.

The first row that fits decides.

| What is true | Status |
| --- | --- |
| It is finished | Done |
| It won't be done | Canceled |
| It is a map (labeled `wayfinder:map`) and has child issues | In Progress while a child is In Progress or In Review, otherwise Backlog |
| It is on hold | Backlog, with a note |
| The pull request whose merge will finish it is open and ready for review, not a draft | In Review, until the merge |
| Somebody has it and is working on it, or is waiting briefly to go on | In Progress |
| Nobody has assessed it yet | Triage |
| It can't start or go on | Backlog, with a note if it was started |
| Anything else: it can be started | Todo |

**Where to set it.** Set the status in Linear on the issue that is synced with exactly this issue's URL (`syncedWith` in Linear's tools). A plain link to the issue doesn't count. Without access to Linear, leave the status as it is and report the change that is due.

**Linear also moves issues by itself** when a linked pull request changes. Opening a draft, for example, can move an issue back to Todo. This happens a few seconds later. So after you open, convert, mark ready, merge, or close a pull request, wait a minute, read the issue's status, and set it again from the table.

**Assessing an issue takes it out of Triage.** When you label an issue as ready, set its status from the table in the same step. An issue waiting for information goes to Backlog.

**Close an issue labeled `wontfix` as not planned,** and then check that it reads Canceled. If it reads Done, set it to Canceled.

**When your work has to wait,** write a comment that says what it waits for. If another issue blocks it, set the blocking link. If you can go on with another part, or the wait is short and you will go on yourself, keep the issue. Put it down if the work has stood still or will stand still for more than seven days, or if you won't go on and nobody takes it over from you. To put it down, say in the comment what is done, where it is, and what has to happen before the work goes on. Take your name off it. Then set the status from the table again. That is usually Backlog, but a ready pull request whose merge will finish the issue keeps it In Review, and a map follows its own row.

**A hold always puts the issue down,** with its note. If you put the issue down and its ready pull request is waiting for anything other than a review or the merge, give the issue a hold, or turn the pull request back to draft.

**When the last blocker is gone,** read the comment about the wait, and then set the status from the table. Don't count on an issue to move by itself.

**Read it back.** After each change, read the issue in both GitHub and Linear.

**Hold notes.** A hold note gives the date, the owner, the reason, and what ends the hold. Write it before moving the issue to Backlog. A map on hold still gets its hold note, and its status follows the map row.

**Assessed issues.** An issue with a recorded intake counts as assessed even without a label. An issue with a `wayfinder:` label other than `wayfinder:map` counts as assessed, unless it is labeled `needs-triage`.

[Provingkit's tracker page](https://github.com/nisavid/provingkit/blob/main/docs/agents/issue-tracker.md) explains these status rules. Where the two pages differ, this repository's page decides. Its claim lines and leases apply only in a repository whose own tracker page carries them.

### Pass issue text through a file

Write every title, body, and comment with your file tool, each to a new file at a path you choose in a folder of your own (`mktemp -d` makes one). Give the command only that path, never the text itself, and keep double quotes around `$(cat <file>)`. Write out the file's full path, in quotes if it has a space, and check that the file exists before you run the command. With `gh api`, pass a text field only as `-F <field>=@<file>`. This rule covers issues and pull requests, including `gh` commands without an example below.

- **Create an issue:** `gh issue create --title "$(cat <title-file>)" --body-file <body-file>`
- **Comment on an issue:** `gh issue comment <number> --body-file <file>`
- **Close an issue:** post the explanation with `gh issue comment <number> --body-file <file>`, then run `gh issue close <number>`, or `gh issue close <number> --reason "not planned"` to close as not planned. On an already-closed issue, `gh issue close --comment` drops the comment and still exits 0.
- **Resolve a Wayfinder ticket:** `gh issue comment <number> --body-file <answer-file>`, then run `gh issue close <number>`, then append a context pointer (gist and link) to the map's Decisions-so-far.

## Wayfinding operations

A Wayfinder map is one issue labeled `wayfinder:map`. Its tickets are native
GitHub sub-issues labeled `wayfinder:research`, `wayfinder:prototype`,
`wayfinder:grilling`, or `wayfinder:task`. Use Wayfinder's map body and ticket
contracts; maps and their decision tickets use only these labels rather than
the ordinary intake labels above.

The examples require GitHub CLI 2.94.0 or later. Check `gh --version` before
using them. Bind `MAP` and `TICKET` to issue
numbers in this repository, `BLOCKER_URL` to the prerequisite issue's full URL,
and `TICKET_LABEL` to its Wayfinder type. Bind `DRIVING_DEVELOPER` to the
developer driving the map, `nisavid` for Ivan’s workflow. Each `<...-file>`
stands for the full path of a UTF-8 file written as described under
[Pass issue text through a file](#pass-issue-text-through-a-file).

```sh
# Create the map, then its children using the returned map number.
gh issue create --repo nisavid/systools --title "$(cat <map-title-file>)" --body-file <map-body-file> --label wayfinder:map
gh issue create --repo nisavid/systools --title "$(cat <ticket-title-file>)" --body-file <ticket-body-file> --label "$TICKET_LABEL" --parent "$MAP"

# Enumerate this map's children, preserving the map's order.
gh api --paginate "repos/nisavid/systools/issues/$MAP/sub_issues" --jq '.[] | {number, title, state, assignees}'

# Inspect a candidate child's blockers before claiming it.
gh issue view "$TICKET" --repo nisavid/systools --json number,state,assignees,blockedBy,comments

# Wire a native dependency, including a cross-repository prerequisite.
gh issue edit "$TICKET" --repo nisavid/systools --add-blocked-by "$BLOCKER_URL"

# Claim before work; resolution records the answer before closure.
gh issue edit "$TICKET" --repo nisavid/systools --add-assignee "$DRIVING_DEVELOPER"
gh issue comment "$TICKET" --repo nisavid/systools --body-file <answer-file>
gh issue close "$TICKET" --repo nisavid/systools

# Append a context pointer (gist and link) to Decisions-so-far in the freshly
# read map body, preserving other edits.
gh issue view "$MAP" --repo nisavid/systools --json body --jq .body
gh issue edit "$MAP" --repo nisavid/systools --body-file <updated-map-body-file>
```

The frontier is the open, unassigned children whose blockers are all closed,
leaving out any that are on hold, or put down and still waiting on what the note
names. Choose the first such child in map order. Check the current blocker
states; missing or incomplete dependency data is not evidence that a ticket is
ready.
Read the map again immediately before publishing an updated body, and preserve
concurrent edits.

For `gh issue edit --add-blocked-by`, identify the blocker by issue number or
URL; use a full URL across repositories. For a direct REST request, including
`gh api`, the `issue_id` field takes the blocker's integer database ID, obtained
from the issue's REST `id` field. An issue number and GraphQL node ID are not
substitutes for that integer.

If GitHub sub-issues are unavailable, put `Part of #<map>` in each child and
link the children in the map's task list. If native dependencies are
unavailable, put explicit `Blocked by` issue links in the dependent body and
check every blocker before claiming work.
