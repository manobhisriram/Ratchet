# 0006. Accept rule: paired bootstrap on validation, regression set, human approval

## Context

Automatic harness edits overfit easily: small suites, noisy agents, and proposers that see the failures they are fixing.

## Decision

* Mine failures from `train` only. Decide on `validation` only. Evaluate `held_out` only for already-accepted candidates, for reporting.
* Compare candidate and current spec on the same tasks and seeds; accept only if the one-sided 95% lower bound of the paired bootstrap difference (over tasks) is above zero **and** the mean gain is at least `min_effect` (default 5 points).
* Reject any candidate that makes a regression-set task worse, breaks a train or validation grader check that passed in every attempt before (added after the ITDesk suite grew, see #11: a blunt fix can break only tasks that already failed for another reason), grows tokens or cost per attempt by more than 25%, or diverges more often in replay.
* Lint before evaluating and again at approval. Never apply automatically: a human approves, and the approval is recorded with name and reason.

## Consequences

* Conservative: with ~20 validation tasks only sizable gains pass. That is intended.
* Held-out numbers are honest transfer estimates as long as nobody tunes on them.
* Benchmarks that need many iterations auto-approve, and are labelled as such.
