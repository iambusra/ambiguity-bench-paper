# Publish this new repository

The intended destination is a new private GitHub repository,
`iambusra/ambiguity-bench-paper`. The existing item-development repository
`iambusra/ambiguity-bench` is preserved and is not overwritten.

The source snapshot is initialized as a local Git repository. After reviewing
the initial commit, run from this directory on a computer with working GitHub
CLI access:

```bash
bash scripts/publish_github.sh
```

The helper checks the source boundary and clean committed state, verifies
GitHub access, creates the new private repository and pushes the commit. It
refuses to proceed if an `origin` remote already exists. Pass another
`OWNER/NAME` as its first argument to choose a different new destination.
It does not change existing repositories or publish the dataset.

During assembly, `gh api user` could not reach `api.github.com`. The browser
route was unavailable and native computer-use permission was not granted.
These access failures prevented confirming a GitHub repository or push. No
credentials were changed and no broader permissions were requested.

Before making the code public, the authors still need to settle code/data
licenses and complete the paper citation and final HF location. Missing
historical generation/selection materials are listed in `availability.md`.
