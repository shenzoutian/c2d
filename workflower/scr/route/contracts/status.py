"""Terminal status vocabulary shared by every rollup.

Each rollup (one pipeline view, one batch selection, the CLI run verdict)
decides its own precedence, because they summarize different scopes, but they
all speak exactly these words: a status that is not here is a bug, not a new
state.
"""
COMPLETE = 'complete'
PARTIAL = 'partial'
HELD = 'held'
FAILED = 'failed'
INTERRUPTED = 'interrupted'

TERMINAL = (COMPLETE, PARTIAL, HELD, FAILED, INTERRUPTED)
