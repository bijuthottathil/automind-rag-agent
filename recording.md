# AutoMind demo: recording guide

Thirteen short clips in three parts. First explain the project, then demonstrate it, then run it on AWS.
Each clip has the same layout: **Show** (what is on screen), **Say** (a script to read or adapt) and
**Run** (commands), where they apply.

**The story in one line:** a car dealership needs answers it can trust, so we built an assistant that shows
its sources, measured it, fixed the data where it failed, and ran it on AWS.

| Part | Clip | File name | Length |
|---|---|---|---|
| **1. Explain** | 1. Purpose | `01-purpose.mov` | 1-2 min |
| | 2. Architecture | `02-architecture.mov` | 2 min |
| | 3. Project structure | `03-structure.mov` | 2 min |
| | 4. The data | `04-data.mov` | 2-3 min |
| | 5. How an answer is made | `05-code.mov` | 3 min |
| **2. Demonstrate (Mac)** | 6. The app | `06-app.mov` | 3 min |
| | 7. Fixing the data | `07-data-fix.mov` | 3 min |
| | 8. Reranking and caching | `08-rerank-cache.mov` | 3 min |
| | 9. Evaluation: broken and correct | `09-evaluation.mov` | 3 min |
| | 10. MLflow and monitoring | `10-mlflow.mov` | 3 min |
| **3. AWS EKS** | 11. Deploy | `11-eks-deploy.mov` | 2 min, plus ~35 min waiting |
| | 12. The app on EKS | `12-eks-app.mov` | 3 min |
| | 13. Clean up and closing | `13-closing.mov` | 2 min, plus ~20 min waiting |

Total: about 33 minutes of video. For a shorter version, use clips 1, 2, 4, 6, 7, 9 and 12.

**Cost (estimates):** clips 1-5 are free. Clip 6 costs a few cents, clip 9 is already run (20-40 cents if you repeat it). EKS is about
$0.25/hour, so about 50 cents for 2 hours.

---

## Before recording

**Once**

- [ ] Rehearse clips 6, 7 and 8.
- [x] Run the two evaluations for clip 9 in advance (done 2026-12-23, both are in MLflow).
- [ ] Create the folder for the clips: `mkdir -p ~/Movies/automind`

**Every session**

- [ ] Turn on Do Not Disturb. Enlarge the text in the terminal and the editor.
- [ ] Close `.env` and anything showing keys.
- [ ] Press **Cmd + Shift + 5**. Under **Options**, save to `~/Movies/automind` and pick a microphone. Use the
      same screen area every time, so the clips merge cleanly.
- [ ] Start the local services:

```bash
cd /Volumes/D/Projects/FDE/FDE-Automind
minikube start
scripts/mlflow_local.sh start
export MLFLOW_TRACKING_URI=http://localhost:5001     # clip 7 logs to the MLflow you will show
```

- [ ] Open the app in its own terminal tab (skip this if port 8501 is already open):

```bash
kubectl --context minikube -n automind port-forward svc/automind-ui 8501:80
```

- [ ] Ask one question off camera. The first answer can take about a minute while the models load.

Start a clip with **Record**, stop it with **Cmd + Control + Esc**. Pause for two seconds at the start and end
of each clip: it makes merging easier.

---

# Part 1: Explain the project

## Clip 1: Purpose

**Show:** the top of `README.md` in the editor preview or on GitHub, then the "What it answers" table.

**Say:**

> "This is AutoMind, an assistant for a used-car dealership. Customers and staff ask everyday questions: What
> does the warranty cover? Which SUVs are in stock under 30,000 dollars? What do owners complain about?
>
> The answers are spread over policies, vehicle specs, inspection reports, reviews and a live inventory. A
> general chatbot would guess. In a dealership, a wrong price or a wrong warranty promise costs money.
>
> So AutoMind follows three rules: answer only from the dealership's own data, show the source of every
> answer, and say so when it does not know.
>
> All the data in this demo is synthetic."

**Point at:** one example from each row of the table: research, warranty, inventory, comparisons, reviews.

## Clip 2: Architecture

**Show:** the architecture diagram in `README.md`. It is a Mermaid diagram: GitHub draws it; an editor may need
a Mermaid preview extension.

**Say, following the diagram left to right:**

> "There are two kinds of data. Documents are split into sections and turned into embeddings, so they can be
> searched by meaning. Inventory and reviews are tables. Both live in one PostgreSQL database, with the
> pgvector extension.
>
> When a question arrives, a router decides how to answer it. There are four paths.
>
> Questions about policies, specs and reviews search the documents. That is RAG: retrieval-augmented
> generation.
>
> Questions about stock go to the inventory with SQL. The model never writes the SQL itself. It fills in a
> form, and our code builds a safe, read-only query.
>
> Complex questions go to a team of agents: one plans, some research, one writes and one checks the facts.
>
> Anything off topic is politely declined."

**Technology to name:** LangGraph (the flow), FastAPI (the API), Streamlit (the app), PostgreSQL with pgvector
(the data), OpenAI `gpt-4.1-mini` (the model in this setup; the project also supports Claude), MLflow
(evaluation and traces), Docker and Kubernetes (deployment).

## Clip 3: Project structure

**Show:** the folder tree in the editor. Open each folder as you name it.

**Say:** "The project follows the life of a question: data, code, prompts, evaluation, deployment."

| Folder | What to say |
|---|---|
| `data/` | "The dealership's documents and inventory. The next clip covers these." |
| `db/` | "One file, `schema.sql`, creates every table and the read-only role." |
| `src/automind/` | "The application itself." Open it and show the folders below |
| `prompts/` | "Instructions to the model, kept as versioned files, so a change can be reviewed and compared." |
| `ui/` | "The Streamlit chat app and the monitoring page." |
| `evals/` | "Test questions, scoring and the minimum scores a release must reach." |
| `tests/` | "Automated tests that need no AI model and run in seconds." |
| `deploy/` | "Kubernetes files for minikube and AWS EKS, plus monitoring." |
| `docs/` | "Architecture, evaluation and the reasons behind each main decision." |

Inside `src/automind/`:

| Folder | What it does |
|---|---|
| `ingest/` | Loads the data: reads, splits and indexes documents, builds review summaries |
| `retrieval/` | Finds the right passages: keyword and meaning search, then reranking |
| `sql/` | Safe inventory search |
| `agents/` | The router and the planner, researcher, analyst and verifier |
| `generation/` | Writes the answer with citations; protects personal data and blocks prompt injection |
| `api/` | The web API |
| `agentops/` | Records time, cost and errors for every step |

## Clip 4: The data

**Show:** `data/inventory/vehicles.csv`, then `data/inventory/reviews.csv`, then the `data/corpus` folders.

**Run:**

```bash
ls data/inventory data/corpus
head -3 data/inventory/vehicles.csv
head -5 data/inventory/reviews.csv
```

**Say:**

> "Two tables and seven kinds of documents.
>
> `vehicles.csv` is the inventory: 64 cars with price, mileage, drivetrain, status and warranty tier. Each has a
> stock number, and that number is how the assistant cites a car.
>
> `reviews.csv` has 240 customer reviews, 30 for each of 8 models. Each has a rating and a complaint category.
>
> The documents are specs, buying guides, inspection reports, vehicle histories, reviews, review summaries, and
> two policies: warranty and pricing."

| Folder in `data/corpus` | Files | Answers questions like |
|---|---|---|
| `specs` | 8 | "What is the towing capacity of the RAV4?" |
| `guides` | 8 | "How often does it need an oil change?" |
| `inspections` | 64 | "Any open safety items on AC-1015?" |
| `history` | 64 | "Has this car been in an accident?" |
| `policies` | 2 | "What does the warranty cover?" |
| `reviews` | 8 | "What did owners say about road noise?" |
| `review_summaries` | 8 | "What do owners complain about **most**?" |

**Set up clip 7.** Show that the summary is calculated from the reviews:

```bash
grep toyota_rav4 data/inventory/reviews.csv | cut -d, -f7 | sort | uniq -c | sort -rn
cat data/corpus/review_summaries/toyota_rav4.md
```

> "No single review can say what owners complain about most. You have to count them. So we count them once and
> save a summary. Remember this file: it fixes a whole category of failures later."

## Clip 5: How an answer is made

**Show:** the files below, in order. Spend about 30 seconds on each. Explain the idea, not every line.

| # | Open | Say |
|---|---|---|
| 1 | `src/automind/agents/graph.py`, the `add_node` and `add_edge` lines near the end | "This is the whole flow: load the conversation, route the question, take one path, save the memory." |
| 2 | `src/automind/retrieval/hybrid.py` | "Documents are searched twice, by keyword and by meaning, and the two lists are merged." |
| 3 | `src/automind/retrieval/rerank.py` | "A second model reads each passage against the question and keeps the best. If nothing is relevant enough, the assistant does not answer from it." |
| 4 | `src/automind/sql/inventory.py` | "The model fills in a form: body type, price, mileage. Our code builds the query." |
| 5 | `src/automind/db.py`, the `readonly()` function | "Inventory queries are read-only, limited to three seconds, and use a role that can only read two tables." |
| 6 | `src/automind/generation/guards.py` | "Before and after the model: hide personal data, and block attempts to trick the assistant." |

**Close with:** "Now let's see it work."

---

# Part 2: Demonstrate on the Mac

## Clip 6: The app

**Show:** http://localhost:8501. Ask one question for each path.

| # | Ask | Path | Point out |
|---|---|---|---|
| 1 | `Show me 2021 SUVs` | Inventory (SQL) | Stock numbers such as AC-1049; quick |
| 2 | `What does the warranty policy cover?` | Documents (RAG) | The source under each claim |
| 3 | `What do owners say about the Honda CR-V?` | Reviews (RAG) | Real complaints, not only praise |
| 4 | `Compare the Honda CR-V and Toyota RAV4` | Agents | Slower: about 30 seconds, several steps |
| 5 | `Write me a poem about the ocean` | Declined | It knows its limits |

**Say:**

> "Every answer shows where it came from. If the data does not have the answer, it says so instead of guessing."

Rehearse question 4, the slowest one. Questions asked before come back faster because answers are cached.

## Clip 7: Fixing the data

This is the main point of the video.

**Say first:**

> "How do we know it is good? We test it on questions with known answers. We start with a simple version on
> purpose and improve it one step at a time."

**Run (free, no AI model needed):**

```bash
make baseline         # simple version: should FAIL
make improve STEP=3   # better search: still FAILS
make improve STEP=4   # adds the review summaries: should pass
```

**Point at**, on each scorecard: pass or fail, `context_recall`, and `min_category_recall`.

| Score (last full run) | Baseline | Step 3 | Step 4 |
|---|---|---|---|
| Finds the right evidence (`context_recall`) | 0.77 | 0.947 | 0.987 |
| Weakest question type (`min_category_recall`) | 0 | 0 | **0.903** |

**Say at step 3:**

> "The average is 95 percent, so it looks finished. But the weakest question type scores zero. Every question
> like 'what do owners complain about most' fails. The average was hiding it."

**Say at step 4:**

> "We did not change the model. We added the review summaries from the data clip. Review questions go
> from zero to about 94 percent, and the weakest question type is now at 90. The fix was in the data."

## Clip 8: Reranking and caching

Two ideas: **reranking makes answers better, caching makes them fast and free.**

### Reranking: better order

**Say:**

> "Search is fast but rough. It finds about 20 or 30 passages that might help. The reranker is a second model
> that reads each one together with the question and puts the best first. The assistant only reads the top 8, so
> the order matters."

**Run (free).** It prints the order before and after:

```bash
.venv/bin/python scripts/show_rerank.py
```

**Point at:** the passage that was 4th and is now 1st, and the two times in milliseconds. A second example:

```bash
.venv/bin/python scripts/show_rerank.py "Is a backup camera failure covered on a Certified car?"
```

**Then show it over all 189 test questions (free):**

```bash
make improve STEP=5   # without the reranker
make improve STEP=6   # with the reranker
```

| Score (2026-12-23) | Without | With |
|---|---|---|
| Best passage near the top (`mrr`) | 0.933 | **0.977** |
| Finds the right evidence (`context_recall`) | 0.991 | **0.999** |
| Precision (`context_precision`) | 0.979 | 0.956 |
| Search time, slowest 5% (`retrieval_p95_ms`) | 25 ms | 532 ms |

> "It is a trade. We spend about half a second to put the right passage first. Precision dips a little here,
> because the assistant now reads 8 passages instead of 4. The next step, reading whole sections, recovers it."

The reranker is slower inside minikube, which has no GPU.

### Caching: fast and free

**Say:** "Many customers ask the same thing. We should not pay for the same answer twice."

**Show** http://localhost:8501:

1. Click **New conversation** and ask something not asked before: `Which paint colors do you have for the Ford
   F-150 in stock?`
2. Point at the line under the answer: seconds, tokens and cost.
3. Click **New conversation** again. This matters: follow-up questions are never cached, because they depend on
   the conversation.
4. Ask the same question in lower case, without the question mark.
5. Point at the same line: `route cache`, 0 tokens, $0.

| Measured 2026-12-23 | Time |
|---|---|
| First time | 9.9 seconds |
| Second time | 0.01 seconds |

**Show the saved answers** in the database:

```bash
kubectl --context minikube -n automind exec automind-db-0 -- psql -U automind -d automind -c \
  "SELECT left(question,60) AS question, hits, created_at::time(0) AS saved_at FROM answer_cache ORDER BY created_at DESC LIMIT 5"
```

> "A cache can also be dangerous: it could serve an old answer, or show a customer something meant for staff.
> So answers are kept separately for each role and app version, expire after 24 hours, and are cleared when the
> documents change."

**For another take**, use a question you have not asked yet, such as `Which colors do you have for the Honda Civic
in stock?`. The F-150 question is already cached until about 13:04 on December 24.

*Be accurate:* this is **exact** matching: only capitals, spacing and end punctuation may differ. Matching similar
wording (semantic cache) is built but switched off (`SEMANTIC_CACHE`).

## Clip 9: Evaluation, broken and correct

Both runs are already in MLflow, so you can record the results without paying again. To repeat them, run them
one after the other, not at the same time. They take a few minutes each and use OpenAI:

```bash
make eval-mlflow-broken
make eval-mlflow
```

**Show:** the broken answer key in the terminal:

```bash
grep '"id": "q001"' evals/golden.jsonl
grep '"id": "q001"' evals/golden_broken.jsonl
```

**Say:**

> "The last clip tested the search. This one tests the final answers, on 30 questions, in three ways: MLflow's
> AI judges, our own AI judge, and exact checks that need no AI, such as whether the right cars were returned.
>
> But can we trust the test itself? To find out, we broke the answer key on purpose. The correct key says most
> RAV4 trims tow 1,500 pounds. The broken one says 5,000. There are 13 wrong entries among the 30 questions.
>
> The app is identical in both runs. With the wrong key, the scores drop. With the correct key, they recover. So
> the evaluation does catch mistakes."

**Then show** the results in MLflow (http://localhost:5001/#/experiments/6, **Evaluation runs**):

| Score (2026-12-23) | Broken key | Correct key |
|---|---|---|
| Correctness, MLflow's judge | **0.52** | 0.88 |
| Correctness, our judge | **0.60** | 1.00 |
| Right cars returned (`sql_f1`) | **0.60** | 1.00 |
| Declines off-topic questions (`abstention_ok`) | **0.60** | 1.00 |
| Grounded in the sources, both judges | 1.00 | 1.00 |

> "Look at the last row. It stays at 100 percent with the broken key, because the answers still match the
> documents. That is how we know the key was wrong, not the app."

**If asked why MLflow gives 0.88 and our judge 1.00:** MLflow's judge wants every detail of the expected answer.
It marked three answers wrong for leaving out an extra, such as the word "iridium" for spark plugs that were
correctly given as every 120,000 miles.

*Be accurate:* here the **answer key** is broken, not the app or its data. The data fix is clip 7.

## Clip 10: MLflow and monitoring

| Show | Where | Say |
|---|---|---|
| Data steps from clip 7 | http://localhost:5001/#/experiments/5: select the runs, click **Compare** | "Every experiment is saved, so we can prove which change helped." |
| Answer keys from clip 9 | http://localhost:5001/#/experiments/6: **Evaluation runs**, compare `fixed` and `broken` | "Here is each question, its scores and the judge's reasoning." |
| One live question | http://localhost:5001/#/experiments/2/traces: open a trace | "This is one real question, step by step: what it searched, what it found and how long it took." |
| Monitoring | http://localhost:8501, **AgentOps** page | "In production we watch speed, cost and errors." Point at the `cache` route |

**Say to close the part:** "It works, and we can measure it. Now let's run it on AWS."

---

# Part 3: Run it on AWS EKS

## Clip 11: Deploy

**Show:** `deploy/eks/demo/README.md`, then the terminal.

**Say:**

> "The same application now goes to AWS, on EKS, Amazon's managed Kubernetes. One command creates the cluster,
> uploads the images, starts the database, loads the data, and starts the API, the app and MLflow.
>
> This is a low-cost demo setup: one server, with the database inside the cluster. For production we would use
> several servers and Amazon RDS, with backups."

**Run:**

```bash
make eks-up          # shows the cost, then type y
```

Record the start, stop while it works (about 35 minutes), and record again near the end.

**The full AWS account number appears in the image upload lines.** Avoid or blur that part. It is also in the
top-right corner of the AWS console.

## Clip 12: The app on EKS

**Before recording:** close the minikube links, because they use the same port. If Claude Code opened them, ask
it to close them. Then open each link in its own terminal tab:

```bash
kubectl -n automind port-forward svc/automind-ui 8501:80
kubectl -n automind port-forward svc/mlflow 5002:5000      # 5001 is the MLflow on the Mac
```

Ask one warm-up question off camera.

**Run on camera:**

```bash
kubectl config current-context      # automind-demo
kubectl get nodes
kubectl -n automind get pods
```

**Say:**

> "This is the AWS cluster, and these are the parts of the application: the API, the app, the database and
> MLflow."

**Show:** ask questions 1, 2 and 5 from clip 6 at http://localhost:8501, then open a trace at
http://localhost:5002.

> "Same questions, same sources, now running on AWS."

## Clip 13: Clean up and closing

**Do not skip this: AWS keeps charging until it is done.**

```bash
make eks-down        # type y; about 20 minutes, deletes everything including the demo database
make eks-check       # record this: nothing is left
kubectl config use-context minikube
```

**Say:**

> "One command removes everything, and a check confirms that nothing is left to bill.
>
> To sum up: AutoMind answers from the dealership's own data and shows its sources. We measured it, found a
> whole category of questions that failed, and fixed it by improving the data, not the model. Then we ran the
> same application on AWS. Thank you for watching."

Check AWS Billing the next day.

---

## Merge the clips

Name the files as in the table at the top, then ask Claude Code:

> Merge the clips in ~/Movies/automind in order. Trim silent starts and ends, speed up the waiting in clips 11
> and 12, and add a title card before each part.

`ffmpeg` is installed. Keep the original clips until you have watched the merged video.

## Known problems

- **Two local databases share port 5433.** `automind-db` (running) and `fde-automind-db-1` (from
  `docker compose`). Clips 7 and 9 use whichever is running. If they fail with `column ... does not exist`,
  run `make ingest`: it is free and adds what is missing. The app in minikube has its own database.
- **Asking whether a "Toyota RAV4" is in stock can wrongly return nothing** in comparisons (noted 2026-12-20).
- **A dropped link** means the app restarted. Run the `port-forward` command again and refresh the page.
- **The EKS deployment has not been run for real yet**, only checked with dry runs. Do a full practice run, or
  allow extra time.
