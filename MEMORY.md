# MEMORY.md — G26, M2 structured fact memory

M2 stores a per-session list of typed user facts. Each entry records the fact
type, the matched text, its source turn and a score. The default limit is 12
facts. The agent can still select M0 through the existing memory factory.

## Write policy

After each answer, M2 scans the current user message for section or case
references, dates, party roles and short descriptions of the legal matter.
The fact key is the type and case-folded value. Repeated matches refresh the
source turn. The memory stores only matches from the user message. Answers,
retrieved document contents and tool outputs stay in graph state and traces.

On write and read, the score is 0.45 times relevance plus 0.20 times recency
plus 0.35 times importance. Relevance is the fraction of fact terms also
present in the current message, excluding common words. Recency is
1 / (1 + turns elapsed). Importance is 1.0 for sections and case IDs, 0.9
for the matter, 0.75 for dates and 0.65 for parties. On write, the top 12
facts survive, with the newer source turn winning score ties.

A correction in the form “new value, not old value” or “new value instead
of old value” removes the explicitly superseded value when both sides have
the same fact type. When a yearless old date uniquely matches a stored full
date, the correction carries the year forward to a single yearless replacement.
Ambiguous short dates and corrections outside these patterns can be missed.

## Read policy

M2 reranks facts against the current question and admits whole lines only
when the resulting text fits the token budget. The selected legal references
and matter descriptions also become retrieval hints. A user-supplied
reference does not count as a retrieved source.

## Examples to verify in the final traces

- Normal recall. The user mentions section 72 of the Transfer of Property
  Act in the first turn and later asks what amended it. The section reference
  should appear in the later read span.
- Correction. The user gives 3 March and then writes “It was 5 March, not
  3 March.” The next read should include 5 March and omit 3 March.
- Extraction limitation. “The other person was my cousin” does not match
  the current party list. The read span can omit the relationship even when
  the follow-up depends on it.

Replace these verification notes with the observed trace excerpts and final
answers after real model runs.
