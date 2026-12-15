# PRTS contributor guidelines

## Repository role

PRTS is the main repository for the PRTSA architecture implementations and their design documentation. It is not an experiment-results repository. Experiment protocols, training runs, diagnostics, result notes, datasets and checkpoints belong to separate experiment repositories, for example [PolarRWKV](https://github.com/Pen-NineCat/PolarRWKV).

## Source layout

- `PolarLIF/vN/` — each PolarLIF architecture version
- `PolarAttention/vN/` — each PolarAttention architecture version
- `PolarEncoder/vN/` — each PolarEncoder architecture version
- `PolarRWKV/vN/` — each PolarRWKV architecture version
- `Common/` — version-independent support that must not define model behaviour
- `Docs/Architecture/` — architecture design notes
- `Tests/` — architecture and operator tests
- `assets/` — repository images

Architecture versions coexist on the default branch. Do not create a branch per architecture version. A new version normally copies the previous version directory and evolves separately, while the old version remains importable.

Do not modify a released version directory after a tag or experiment manifest references it. During the initial import, before the first release tag, corrections may be made on the initialization feature branch; once a tag is published, code that the frozen results reference is immutable. Create a new version directory for any further change.

Architecture packages must not import experiment-specific datasets, training scripts or result files. Shared constants and value types belong in `Common/`.

## Dependencies and environment

- Use the repository's `pyproject.toml`, `uv.lock` and `.python-version`. Keep the pinned Python and CUDA-enabled PyTorch versions unless a version change is explicitly approved.
- Use `uv` for the environment. Do not depend on a sibling project's virtual environment.
- After changing dependencies, update `uv.lock` with `uv lock` and commit it separately from unrelated changes.
- Run commands from the repository root.

```powershell
uv sync --locked --offline --no-python-downloads
uv run --locked python -m unittest discover -s Tests
```

## Development workflow

1. Start from the default branch and update it.

```powershell
git switch master
git pull --ff-only
git switch -c feat/<topic>
```

2. Make the smallest appropriate change. For a new architecture version, add a new version directory; for a fix to the current version, change only the version you are working on.
3. Run the tests relevant to the change, and run the full `Tests` suite before opening a pull request.
4. Update the relevant design notes, `README.md` architecture table and any version index.
5. Commit with a descriptive message and push the feature branch.

```powershell
git add <files>
git commit -m "feat: <summary>"
git push -u origin feat/<topic>
```

6. Open a pull request into `master`. Review and merge there; do not push feature work directly to `master` after initialization.

Branch names:

- `feat/<topic>` — new code or documentation
- `fix/<topic>` — corrections
- `docs/<topic>` — documentation-only changes
- `test/<topic>` — test-only changes
- `release/<version>` — only when an older release line needs maintenance

Commit message prefixes: `feat:`, `fix:`, `docs:`, `test:`, `chore:`.

## Releases and architecture versions

Releases are repository snapshots, not branch switches. After a PR is merged, create an annotated tag on the merge commit and push it:

```powershell
git switch master
git pull --ff-only
git tag -a v0.2.0 -m "PRTS architecture snapshot v0.2.0"
git push origin v0.2.0
```

Use semantic versions for repository releases. Each release must leave a stable, reachable commit that experiment repositories can pin. Do not move or delete a tag that an experiment repository or a frozen result record references.

If an experiment repository already pins a feature-branch commit, create the release tag for that commit before deleting the feature branch. Prefer pinning a full commit SHA in the experiment repository and recording the human-readable tag in its documentation.

## Experiment repositories

Each study keeps its own repository. Experiment repositories must:

- pin the exact PRTS commit they use in `pyproject.toml` and `uv.lock`;
- record the PRTS commit or tag, the experiment repository tag, and the data hashes used by the result;
- update the PRTS pin in a feature branch and rerun their tests after a PRTS release;
- keep frozen results associated with the old PRTS and experiment commits; do not rewrite old result records in place.

When PRTS changes in a way that can affect numerical results, the experiment repository must treat it as a new version and create new result directories and tags rather than editing old conclusions.

## Data and generated artifacts

Do not commit `.venv`, `Data/`, `Results/`, datasets, checkpoints, or bulk generated output. Publish datasets and result archives as release assets or through a dedicated research-data archive, with checksums recorded in the experiment repository.

## Documentation

- Keep `README.md` as the entry point: architecture versions, code locations, design-note links and experiment-repository links must remain current.
- Keep architecture-specific design notes under `Docs/Architecture/`.
- Use LaTeX for mathematical notation in Markdown and fenced blocks for code or pseudocode.
- Distinguish verified results, deductions and future proposals.
- Do not copy experiment result trees into PRTS just to make them visible from the main repository; link to the experiment repository instead.
