# Affective-state maintenance correction

14 October 2026, submission audit R02.

The current runtime passes the actual previous affective vector to the emotion
engine. The classifier target is blended into the resulting vector afterwards,
at the existing weight of 0.15, rather than replacing the previous vector before
smoothing. A restored conversation state takes precedence over the profile
fallback. The profile cache returns deep copies for separate conversations, and
a newly loaded profile starts from its own normalized trait baseline.

## Regression checks

The nine tests in `agent.test_session_memory.TestEmotionalStateUpdate` cover
recognized classifier labels, bounded classifier influence, missing/invalid
labels, state/profile precedence, profile fallback, consecutive turns, checkpoint
restoration, cached-profile isolation and initialization from the trait baseline.
They use zero stochastic noise and synthetic providers; no model calls are made.
The old implementation fails the regression checks, while the corrected runtime
passes them.

For the audit's controlled example (baseline 0.5, neutral event, FEAR label and
zero noise), previous vectors 0.1 and 0.9 now yield FEAR 0.2988 and 0.7612,
respectively. Previously both yielded 0.6456. These values test state propagation,
not clinical realism or an empirical effect on generated patient responses.

## Relationship to reported experiments

The frozen experiment sources, requests, responses and ratings in the reviewer
package retain the historical implementation used to produce the reported
results. In particular, the eleven-session comparator's source snapshot predates
this correction. Recomputing saved results does not rerun the corrected runtime
and does not evaluate its effect on continuity, clinical coherence or learning.
No reported generation or score has been replaced to support this maintenance
change. `VERSIONS.json` distinguishes the corrected distributed runtime from
the historical experiment sources.
