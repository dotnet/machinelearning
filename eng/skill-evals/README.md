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

Run from the repository root with Git and Node.js 22.15 or newer. CI strictly
lints the skill and spec using the locked Vally version; no model or token is needed.

```sh
export VALLY_TELEMETRY_OPTOUT=1
tools=eng/skill-evals/evaluation-tools
spec=eng/skill-evals/code-review/corpus-replay.vally.yaml
npm --prefix "$tools" ci --omit=optional --ignore-scripts --no-audit --no-fund --replace-registry-host=never
vally="$PWD/$tools/node_modules/.bin/vally"
"$vally" lint --strict --eval-spec "$spec" .github/skills/code-review
```

For replay, use a non-shallow clone. If an exact pinned head is missing, fetch it
with `git fetch --no-tags origin <head-sha>` from upstream ML.NET, not the moving
PR ref. Verify `git merge-base <base-sha> <head-sha>` returns the pinned base.
For a new case, use a temporary copy of the spec with the exact base and head,
absolute guidance source paths, and `--param "MLNET_REPLAY_SOURCE=$PWD"`.
Keep the expected finding and PR discussion out of the staged workspace and prompt.
Keep results outside the repository.

Use the local backend only for a credential-free smoke test; the linked worktree
shares the source Git object database.

```sh
results="$(mktemp -d)"
"$vally" eval --eval-spec "$spec" --tag case=01 --executor mock --model mock \
  --backend local --workers 1 --max-retries 0 --output-dir "$results/smoke"
```

For model runs, use Docker and a temporary directory the daemon can mount.
The runner seeds the pinned checkout and overlays the intended guidance; don't
mount the working checkout or rubric. In the replay shell, leave only the scoped
`COPILOT_GITHUB_TOKEN` and unset `GH_TOKEN` and `GITHUB_TOKEN`. Choose an available
model and use the case tag you want to test; the example runs case 01.

```sh
npm --prefix "$tools" ci --no-audit --no-fund --replace-registry-host=never
unset GH_TOKEN GITHUB_TOKEN
results="$(mktemp -d)"
"$vally" eval --eval-spec "$spec" --tag case=01 --executor copilot-sdk \
  --model gpt-6.2-sol --runs 3 --backend docker --workers 1 --max-retries 0 \
  --output-dir "$results/before"
```

Repeat into `"$results/after"` with only the candidate guidance changed. Hold
the cases, model, reasoning effort and run count constant. Use
`--tag case=02,03,08,09` for the scoped false-positive controls. Verify guidance
reads and check traces for out-of-scope access; discard contaminated trials.
Score completed reviews using [rubric.md](code-review/rubric.md), not Vally's
completion count. Mock runs only verify replay setup, and this corpus does not
measure hosted Copilot Code Review performance on unseen PRs.

</details>
