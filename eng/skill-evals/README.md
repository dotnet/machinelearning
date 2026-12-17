# Skill evaluations

Use these replays to test whether changes to `.github/skills/code-review/` help Copilot catch real ML.NET bugs without adding false positives.
Replays run from a pinned snapshot and don't publish anything to GitHub.

## One-time setup (2 minutes)

1. In **GitHub Settings → Developer settings → Personal access tokens → Fine-grained tokens**, create a token with **no repository permissions** and set **Account permissions → Copilot Requests** to **Read-only**.
2. Export the token as `COPILOT_GITHUB_TOKEN` in your shell environment, then open a Copilot session in `dotnet/machinelearning`. Don't paste the token into chat.

## Step 1 — Reproduce a missed bug or bad comment

> Use `eng/skill-evals` to replay the review of [PR URL] three times at the same commit.
> This is what I want to check: [describe the bug Copilot missed, or paste the bad comment it left].
> Keep that description out of the replay prompts and use it only to score the reviews.
> Summarize what happened in each run in plain English. Don't change tracked files or post anything to GitHub.

## Step 2 — Propose & A/B test a fix

> Propose the smallest general change to `.github/skills/code-review/` or the review instructions that could help, without tailoring the rule to this PR.
> Run a Vally comparison: three runs before and three after with the same snapshot and model.
> Verify from the traces that the agent loaded the changed guidance.
> Replay the clean controls in `eng/skill-evals/code-review/corpus-replay.vally.yaml` to check for new false positives.
> Show me the before/after counts for the target finding and false positives before committing anything.

## Step 3 — Turn a proven win into a PR *(only if Step 2 improved results)*

> Add [PR URL] to the regression suite under `eng/skill-evals`, run the local validation checks, and open a draft PR with the before/after numbers.

If Step 2 shows no improvement or adds noise on the clean controls, stop there.

<details>
<summary>Agent & CI reference</summary>

Run from the repository root with Git and Node.js 22.15 or newer. The pinned
Copilot SDK includes the CLI; no separate CLI install is needed. CI installs
with `--omit=optional` and runs strict lint without a model or token.

```sh
export VALLY_TELEMETRY_OPTOUT=1
tools=eng/skill-evals/evaluation-tools
spec=eng/skill-evals/code-review/corpus-replay.vally.yaml
npm --prefix "$tools" ci --ignore-scripts --no-audit --no-fund --replace-registry-host=never
vally="$PWD/$tools/node_modules/.bin/vally"
"$vally" lint --strict --eval-spec "$spec" .github/skills/code-review
```

Replay in a disposable, non-shallow ML.NET clone with no unrelated credentials.
The local backend creates linked worktrees, not a sandbox. If a pinned head is
missing, fetch its exact SHA with `git fetch --no-tags origin <head-sha>` from
upstream, not the moving PR ref. Check that `git merge-base <base-sha> <head-sha>`
returns the pinned base. Use a fresh output directory outside the clone.

```sh
results="$(mktemp -d)"
"$vally" eval --eval-spec "$spec" --tag case=02 --executor mock --model mock \
  --backend local --workers 1 --max-retries 0 --output-dir "$results/smoke"

unset GH_TOKEN GITHUB_TOKEN
"$vally" eval --eval-spec "$spec" --tag cohort=must-find --runs 3 \
  --backend local --workers 1 --max-retries 0 \
  --output-dir "$results/before"
"$vally" eval --eval-spec "$spec" --tag cohort=control \
  --backend local --workers 1 --max-retries 0 \
  --output-dir "$results/before-controls"
```

For model runs, supply only the scoped `COPILOT_GITHUB_TOKEN`; select an
available model and judge if the defaults are unavailable. Use `--tag pr=<number>`
to narrow a cohort. For a new case, use a temporary copy of the spec with pinned
commits, absolute guidance source paths and `--param "MLNET_REPLAY_SOURCE=$PWD"`.
Keep the expected finding in the rubric, not in the agent prompt or checkout.

Repeat with only the candidate guidance changed, writing to new output
directories. Hold the cases, models, reasoning effort, and run counts constant.
Check traces for guidance reads and out-of-scope access. Must-find prompt
graders score only the final review; read the ungraded controls against the
expectations in their YAML comments. Treat failed runs as unavailable. The mock
checks setup only, and replay scores do not measure hosted Copilot Code Review.

</details>
