# Skill evaluations

The code-review replay suite checks whether changes to the review skill help it
find known defects without repeating known false positives. It uses nine pinned
DataFrame and Tokenizers changes. The default executor is a mock; pull requests
only lint the skill and the eval spec. No replay publishes reviews to GitHub.

## Lint and smoke test

From the repository root, with Git and Node.js 22.15 or newer:

```sh
export VALLY_TELEMETRY_OPTOUT=1
tools=eng/skill-evals/evaluation-tools
spec=eng/skill-evals/code-review/corpus-replay.vally.yaml
npm --prefix "$tools" ci --omit=optional --ignore-scripts --no-audit --no-fund --replace-registry-host=never
vally="$PWD/$tools/node_modules/.bin/vally"
"$vally" lint --strict --eval-spec "$spec" .github/skills/code-review
```

The lockfile uses an anonymous Azure Artifacts npm feed. Lint requires neither
historical Git objects nor a Copilot credential. For replay, use a non-shallow
clone and fetch the missing pinned heads from the upstream ML.NET remote
(`origin` in this example). Fetch the exact SHAs, not the current PR head refs:

```sh
awk '$1 == "ref:" { print $2 }' "$spec" | while read -r head; do
  git cat-file -e "$head^{commit}" 2>/dev/null ||
    git fetch --no-tags origin "$head" || exit 1
done

results="$(mktemp -d)"
"$vally" eval --eval-spec "$spec" --tag case=01 --executor mock --model mock \
  --backend local --workers 1 --max-retries 0 --output-dir "$results/smoke"
```

The mock checks checkout and overlay setup, not review quality. Use the local
backend only for mock runs: linked worktrees expose the source Git object
database.

## Run and compare reviews

Use Docker for model runs, with a temporary directory mounted by the Docker
daemon. The runner seeds the workspace at the pinned head and overlays the
current skill and shared guidance; do not mount the current checkout or the
rubric. Use only a scoped Copilot Requests (Read) token in
`COPILOT_GITHUB_TOKEN` and unset `GH_TOKEN` and `GITHUB_TOKEN` first. Choose a
model available to that account:

```sh
npm --prefix "$tools" ci --no-audit --no-fund --replace-registry-host=never
unset GH_TOKEN GITHUB_TOKEN
"$vally" eval --eval-spec "$spec" --executor copilot-sdk --model gpt-6.2-sol \
  --backend docker --workers 1 --max-retries 0 --output-dir "$results/baseline"
```

Add `--tag case=01` to start with one review. For a comparison, change only
the skill and repeat with the same model, reasoning effort and cases, writing
to a new output directory. Review tool traces for out-of-scope reads, writes or
network requests; the prompt is not a sandbox policy. Discard contaminated
trials and score the final outputs separately using the
[rubric](code-review/rubric.md). Vally reports completion here, not finding
quality. This corpus is for calibration and does not measure hosted Copilot
Code Review behavior or performance on unseen PRs.
