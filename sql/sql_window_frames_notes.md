# SQL Window Frames — First Principles

## 0. The primitive: why windows exist at all

`GROUP BY` collapses N rows into 1. You lose the individual rows.

```sql
select visited_on, sum(amount) from customer group by visited_on;
-- 3 rows in, 1 row out. Original rows gone.
```

A window function computes an aggregate **without collapsing**. Every input row survives and gets an extra column.

```sql
select visited_on, amount, sum(amount) over (...) from customer;
-- 3 rows in, 3 rows out. Each carries an aggregate.
```

**That's the entire idea.** Everything else is answering one question: *for each row, which other rows go into its aggregate?*

That set is called the **frame**.

---

## 1. Deriving the three clauses

If each row needs its own set of "other rows," you need to specify three things:

| Question | Clause |
|---|---|
| Which rows are even eligible? | `PARTITION BY` |
| In what sequence do they sit? | `ORDER BY` |
| How far from the current row do I reach? | frame clause |

```sql
sum(amount) over (
    partition by region      -- eligible pool: same region only
    order by sale_date       -- sequence within that pool
    rows between 1 preceding and current row   -- reach
)
```

Drop `PARTITION BY` → the whole table is one pool.
Drop `ORDER BY` → no sequence, so "preceding" is meaningless; frame defaults to the entire partition.
Drop the frame clause → MySQL supplies a default. **This default is where most bugs come from** (§5).

---

## 2. Working data

Deliberately built with a **tie** and a **gap** — the only two things that make frames interesting.

```sql
create table sales (id int, sale_date date, amount int);

insert into sales values
(1, '2024-01-01', 100),
(2, '2024-01-01', 200),   -- ties with row 1
(3, '2024-01-03', 300),
(4, '2024-01-07', 400);   -- 4-day gap before this
```

| id | sale_date | amount |
|---|---|---|
| 1 | 2024-01-01 | 100 |
| 2 | 2024-01-01 | 200 |
| 3 | 2024-01-03 | 300 |
| 4 | 2024-01-07 | 400 |

---

## 3. The core distinction

> **`ROWS` counts physical rows. `RANGE` compares values in the `ORDER BY` column.**

Everything below follows from that one sentence.

### 3a. Consequence one: ties

`ROWS` sees four distinct rows. `RANGE` sees three distinct *dates*, with rows 1 and 2 as **peers** (identical `ORDER BY` value).

Under `RANGE`, `CURRENT ROW` as a bound means **the whole peer group**, not the single row.

```sql
select id, sale_date, amount,
       sum(amount) over (order by sale_date
           rows between unbounded preceding and current row) as rows_total,
       sum(amount) over (order by sale_date
           range between unbounded preceding and current row) as range_total,
       sum(amount) over (order by sale_date) as default_total
from sales order by sale_date, id;
```

| id | date | amount | rows_total | range_total | default_total |
|---|---|---|---|---|---|
| 1 | 01-01 | 100 | **100** | **300** | **300** |
| 2 | 01-01 | 200 | 300 | 300 | 300 |
| 3 | 01-03 | 300 | 600 | 600 | 600 |
| 4 | 01-07 | 400 | 1000 | 1000 | 1000 |

**Only row 1 differs.** `RANGE` pulls row 2 forward into row 1's frame because they're peers. Row 2 already contained row 1 under `ROWS`, so both reach 300.

Rows 3 and 4 agree in all columns — **peer groups of size 1 make the distinction vanish.** This is why aggregating to one-row-per-date first (a `daily` CTE) neutralises the whole issue.

### 3b. Consequence two: gaps

`n PRECEDING` means different things in each mode:

- `ROWS 2 PRECEDING` → go back 2 **row positions**
- `RANGE INTERVAL 2 DAY PRECEDING` → include rows with date ≥ current date − 2 days

```sql
select id, sale_date, amount,
       sum(amount) over (order by sale_date
           rows between 2 preceding and current row) as rows_2,
       sum(amount) over (order by sale_date
           range between interval 2 day preceding and current row) as range_2
from sales order by sale_date, id;
```

| id | date | amount | rows_2 | range_2 |
|---|---|---|---|---|
| 1 | 01-01 | 100 | 100 | 300 |
| 2 | 01-01 | 200 | 300 | 300 |
| 3 | 01-03 | 300 | 600 | 600 |
| 4 | 01-07 | 400 | **900** | **400** |

**Row 4 is the lesson.**

- `rows_2` → rows 2, 3, 4 → dates Jan 1, Jan 3, Jan 7. A **6-day span** from a frame that was supposed to mean "2 back."
- `range_2` → boundary is Jan 5; nothing exists between Jan 5 and Jan 7 except row 4 → **400**. Correctly reports that nothing sold in the preceding 2 days.

`ROWS` counted three rows and accidentally reached back nearly a week. **Gaps are invisible to `ROWS` and respected by `RANGE`.**

---

## 4. Frame bounds — the full vocabulary

```
{ROWS | RANGE} BETWEEN <lower> AND <upper>
```

| Bound | Meaning |
|---|---|
| `UNBOUNDED PRECEDING` | start of partition |
| `n PRECEDING` | n rows back (`ROWS`) / value − n (`RANGE`) |
| `CURRENT ROW` | this row (`ROWS`) / this peer group (`RANGE`) |
| `n FOLLOWING` | n rows forward / value + n |
| `UNBOUNDED FOLLOWING` | end of partition |

Frames **clip** at partition edges — no error, just a smaller frame.

### Common shapes

```sql
-- running total (never drops anything)
rows between unbounded preceding and current row

-- sliding window of exactly 3 rows
rows between 2 preceding and current row

-- reverse running total
rows between current row and unbounded following

-- centred window
rows between 1 preceding and 1 following

-- rolling 7 days, gap-safe
range between interval 6 day preceding and current row

-- whole partition (needed for LAST_VALUE)
rows between unbounded preceding and unbounded following
```

Applied to the sample data:

| id | date | amt | running | sliding-3 | reverse | centred |
|---|---|---|---|---|---|---|
| 1 | 01-01 | 100 | 100 | 100 | 1000 | 300 |
| 2 | 01-01 | 200 | 300 | 300 | 900 | 600 |
| 3 | 01-03 | 300 | 600 | 600 | 700 | 900 |
| 4 | 01-07 | 400 | 1000 | 900 | 400 | 700 |

Shorthand: `ROWS UNBOUNDED PRECEDING` expands to `ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW`. **Write `BETWEEN ... AND ...` explicitly** — the implied half is exactly where surprises hide.

---

## 5. Trap one: the implicit default

With `ORDER BY` and no frame clause, MySQL supplies:

```sql
range between unbounded preceding and current row
```

Note it's **`RANGE`**, not `ROWS`. So every unframed running total silently groups ties. In §3a, `default_total` matched the `RANGE` column, not `ROWS`.

Without `ORDER BY`, the frame is the entire partition.

**Classic victim — `LAST_VALUE`:**

```sql
-- returns the last value of the PEER GROUP, not the partition
last_value(amount) over (order by sale_date)

-- correct
last_value(amount) over (order by sale_date
    rows between unbounded preceding and unbounded following)
```

---

## 6. Trap two: `ROWS` is non-deterministic under ties

`ROWS` depends on physical row order. When `ORDER BY` has ties, **that order is not defined** — MySQL may return either arrangement.

With `rows between 1 preceding and 1 following`:

| if row 1 processed first | | if row 2 processed first | |
|---|---|---|---|
| row 1 | 300 | row 1 | **600** |
| row 2 | 600 | row 2 | **300** |

Same query, same data, swapped answers. It can change between runs, after an index change, or under parallel execution.

**Fix — make the ordering total:**

```sql
order by sale_date, id   -- id breaks the tie deterministically
```

`RANGE` is immune: peers always get identical frames regardless of processing order.

**Rule:** using `ROWS` with positional offsets? Verify `ORDER BY` is unique. If not, add a tiebreaker.

---

## 7. Trap three: `AVG` divides by row count, not by your intent

`avg()` over a frame divides by however many rows are *in the frame*. If you need a fixed denominator, compute it yourself.

```sql
-- WRONG for "7-day average": divides by 5 if two days are missing
avg(day_total) over (order by visited_on
    range between interval 6 day preceding and current row)

-- RIGHT: fixed denominator
sum(day_total) over (order by visited_on
    range between interval 6 day preceding and current row) / 7
```

---

## 8. Trap four: filtering by row count assumes no gaps

```sql
where rn >= 7          -- WRONG: 7 rows ≠ 7 days
where visited_on >= date_add((select min(visited_on) from customer), interval 6 day)  -- RIGHT
```

Same root cause as §3b: row position is not a proxy for elapsed time.

---

## 9. Worked example — LeetCode 1321, gap-safe

Every trap above appears in this one problem.

```sql
with daily as (
    select visited_on, sum(amount) as day_total   -- §3a: collapse peers first
    from customer
    group by visited_on
),
windowed as (
    select visited_on,
           sum(day_total) over (
               order by visited_on
               range between interval 6 day preceding and current row  -- §3b
           ) as amount
    from daily
)
select visited_on,
       amount,
       round(amount / 7, 2) as average_amount    -- §7
from windowed
where visited_on >= date_add(
    (select min(visited_on) from customer), interval 6 day   -- §8
);
```

Why each choice:

| Decision | Reason |
|---|---|
| `daily` CTE first | multiple sales share a date; without it, peers inflate the frame's row count |
| `RANGE INTERVAL` not `ROWS` | window is defined in days, not rows |
| `sum(...)/7` not `avg(...)` | denominator must be 7 regardless of missing days |
| date filter not `rn >= 7` | 7 rows ≠ 7 days |

Note: this still won't **emit** a row for a missing date. If output is needed for every calendar day, left-join a date spine to `daily`.

---

## 10. Choosing, in one line each

**`RANGE`** when the offset is a real-world quantity — 7 days, €100, 3 months.
**`ROWS`** when you mean literal row positions — previous 3 records, or a running total that must separate ties.

| | `ROWS` | `RANGE` |
|---|---|---|
| Unit | row positions | column values |
| Ties at `CURRENT ROW` | separated | grouped |
| `ORDER BY` required | no | yes; single column for `n PRECEDING` |
| Offset type | integer only | integer or `INTERVAL n unit` |
| Gaps in data | ignored, spans stretch | respected |
| Deterministic under ties | **no** | yes |
| MySQL implicit default | — | **this one** |

---

## 11. Self-test

Given a table with a missing date, predict by hand what each returns:

1. `ROWS 6 PRECEDING`
2. `RANGE INTERVAL 6 DAY PRECEDING`
3. the implicit default

If you can do that on paper, the frame clause is solid.

---

## 12. Reference

- [MySQL 8.0 §14.20.3 — Window Function Frame Specification](https://dev.mysql.com/doc/refman/8.0/en/window-functions-frames.html)
- [OneUptime — ROWS vs RANGE in MySQL](https://oneuptime.com/blog/post/2026-03-31-mysql-window-rows-vs-range/view)
- [jOOQ — ROWS, RANGE, GROUPS](https://www.jooq.org/doc/latest/manual/sql-building/column-expressions/window-functions/window-frame/)
- [mysqltutorial.org — MySQL INTERVAL](https://www.mysqltutorial.org/mysql-basics/mysql-interval/)

**Drills:** [#1321 Restaurant Growth](https://leetcode.com/problems/restaurant-growth/) · [#601 Human Traffic of Stadium](https://leetcode.com/problems/human-traffic-of-stadium/) · [#1454 Active Users](https://leetcode.com/problems/active-users/) · [#550 Game Play Analysis IV](https://leetcode.com/problems/game-play-analysis-iv/) · [#1204 Last Person to Fit in Bus](https://leetcode.com/problems/last-person-to-fit-in-the-bus/)

---

## Appendix — related pattern: gaps and islands

Not a frame topic, but it came up alongside and uses the same "row position vs value" thinking.

**`id − row_number()` is constant within a consecutive run.**

| id | rn | id − rn |
|---|---|---|
| 2 | 1 | 1 |
| 3 | 2 | 1 |
| 4 | 3 | 1 |
| 7 | 4 | 3 |
| 8 | 5 | 3 |

Rows 2–4 share `1` — one island of size 3. Rows 7–8 share `3` — size 2.

```sql
with busy as (
    select id, visit_date, people,
           id - row_number() over (order by id) as grp
    from stadium
    where people >= 100
)
select id, visit_date, people
from busy
where grp in (select grp from busy group by grp having count(*) >= 3)
order by visit_date;
```

Standard technique for streaks, sessions, and consecutive-day retention.
