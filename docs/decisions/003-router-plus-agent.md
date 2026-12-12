# ADR 003: A router in front of fixed paths, with an agent only for complex questions

**Status:** accepted

**Decision.** A Haiku router picks one of five intents (or out of scope) and a `complex` flag. Simple questions take
a fixed RAG or SQL path; only complex ones go to the planner → parallel researchers → analyst ⇄ verifier graph.

**Why.** Most dealership questions are single-hop ("what's the RAV4's towing capacity", "SUVs under $30k").
Fixed paths are faster, cheaper and easier to evaluate. The agent earns its cost on questions like
"which AWD SUV under $32k has the fewest transmission complaints, and what's the monthly payment at 720 credit",
which need several tools and a check.

**Trade-offs.** A router mistake sends the question down the wrong path. Intent and route accuracy are gated in
`thresholds.yaml` (≥ 0.90), and an empty RAG result abstains instead of guessing.
