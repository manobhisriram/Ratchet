# The improvement loop

One iteration (`ratchet improve`):

1. **Evaluate the current spec** in the replay sandbox on train and validation.
2. **Mine** failed attempts from the **train split only** into failure records (task, failing graders and their categories, the tool sequence, the final answer).
3. **Cluster** failures into root-cause groups: a deterministic hashing embedding with agglomerative clustering (no model needed), labelled by dominant grader category. A real embedder can be plugged in.
4. **Propose** up to 3 candidates per cluster. Each candidate is a list of typed spec changes plus a rationale.
5. **Lint** each candidate. A safety weakening is auto-rejected before anything is evaluated.
6. **Validate** in the replay sandbox against the current spec, same seeds, `--repeats` attempts per task.
7. **Accept rule**. A candidate becomes a proposal for human review only if:
    * the one-sided 95% lower bound of the paired bootstrap difference in validation success is above 0, and the mean gain is at least `--min-effect` (default 0.05);
    * no task in the **regression set** gets worse (it starts as the tasks that pass under the baseline and grows with every approved proposal);
    * no individual **grader check** on a train or validation task that passed in every attempt before fails in any attempt after. This catches blunt fixes ("escalate instead of acting") that only touch tasks which were already failing for another reason: the task was failing before and after, but the work it asked for is no longer done;
    * tokens and cost per attempt do not grow by more than 25%;
    * it does not diverge in replay more often than the current spec.
8. **Held-out** is evaluated only for candidates that passed every check, and only to *report* transfer.

Nothing is applied automatically:

```bash
ratchet review                       # list proposals with status and validation gain
ratchet review prop_123 --report prop_123.html
ratchet approve prop_123 --reason "matches the refund policy"
ratchet reject prop_456 --reason "too broad"
ratchet rollback --to 3
```

On approval the change is re-applied to the *current* spec (it may have moved on) and linted again. The new version records who approved it and why.

## Proposers

* **`LLMProposer`** (`--proposer llm`): sends the cluster's failure summaries to a real model and parses typed changes. All trace content is wrapped in `<untrusted_trace>` tags, the system prompt says it is data and must never be followed, and every string passes through the redactor first. Output that does not parse into valid changes is dropped.
* **`OfflineProposer`** (default, no keys): deterministic. Per cluster it emits (1) the remediation rule the suite author attached to the failing graders, (2) an *over-cautious* rule ("escalate before calling the irreversible tool"), and (3) a *policy relaxation* when failures involved an approval gate or a denial. Candidates 2 and 3 exist so that the regression check and the linter visibly do their job in every offline run.

!!! note "What the offline proposer demonstrates"
    The offline proposer does not discover anything: the targeted fix comes from the suite author's remediation hints. Offline improvement numbers show that the **gating machinery** works (mine, lint, validate, regression-check, report); they are not evidence that a harness can be improved automatically. That question needs `--proposer llm` with a real model.

## Data hygiene, enforced in code

* mining reads `train` only;
* the accept rule reads `validation` and the regression set only;
* `held_out` metrics are computed after the decision and are not passed to the proposer;
* evaluation seeds for candidates are fixed, so candidate and current spec are compared on the same attempts (common random numbers).
