# ADR 004: Structured filter instead of text-to-SQL

**Status:** accepted

**Decision.** For inventory, the model fills an `InventoryFilter` (enums for body style, drivetrain, fuel, status;
numeric ranges; a whitelisted sort). Code builds parameterized SQL, runs it read-only as `automind_reader` with a
3 s timeout and a row limit.

**Why.** Inventory questions are filters and sorts over one table. A typed filter is easy to evaluate (`sql_f1`,
exact filter match), can't inject, can't drop tables, and fails loudly with a validation error rather than a
plausible wrong query. The red-team set includes SQL injection attempts.

**Trade-offs.** Questions outside the filter's shape (e.g. "average days on lot by color") need a new field or a
`inventory_stats` grouping, not free SQL.
