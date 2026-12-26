# Contributing to NablaEngine

Thanks for your interest. Bug reports, fixes and new features are all welcome.

## Issues

Please include the NablaEngine version (or commit), GPU, driver, CUDA and MuJoCo versions, and a script that
reproduces the problem, ideally with a model we can run without extra assets. We try to reply within a few days.

## How pull requests are merged

This repository is the release tree. We develop in a separate tree and export each release here. When we accept a pull
request, we port the change into our development tree, then merge your pull request here before the next release, so
your commits stay in this repository's history. We may adapt the change while porting it (for example to fit features
that are not released yet); we'll say so in the pull request.

## What we check

- **Forward reference.** The default physics follows MuJoCo Warp (currently 3.17). A change that brings the default
  closer to MuJoCo Warp is a bug fix. Physics that differs from MuJoCo Warp, for example MuJoCo C's behavior where the
  two disagree, is welcome as an opt-in option with the default unchanged.
- **Default builds unchanged.** Unless the change is a fix, a default build should generate the same code and give
  bitwise the same results. Please say in the pull request whether this holds, and how you checked it.
- **Gradients.** New physics needs a gradient check against central differences.
- **A check script.** Add or extend a script under `scripts/` that exits non-zero on failure, and give the command and
  its output in the pull request.
- **Options documented.** Every new option or environment variable goes into `docs/configuration.md` with its default
  and whether it changes results.
- **No local data.** No machine paths, credentials or large binaries. Third-party data comes from a download script,
  with its license in `THIRD_PARTY_NOTICES.md`.

If you are planning something large, please open an issue first so we can tell you how it fits with work in progress.

## Credit

Add your name to `AUTHORS` in your first pull request, and a line under "Unreleased" in `CHANGELOG.md`. Merged
contributors are thanked in the release notes.
