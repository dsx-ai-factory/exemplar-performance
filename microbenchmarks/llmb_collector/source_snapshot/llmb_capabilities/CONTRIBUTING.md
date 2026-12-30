<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Contributing to llmb-capabilities

Thank you for your interest in contributing to **llmb-capabilities**.

We welcome contributions of all kinds, including bug reports, new features, documentation improvements, and code enhancements. Please follow the guidelines below to help us maintain a productive and collaborative development environment.

By participating, you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Reporting Issues

If you encounter a bug or have a feature request, open an issue and include as much information as possible:

- Steps to reproduce the issue
- Expected and actual behavior
- Python version and environment details
- Logs, screenshots, or error messages

Do not report security vulnerabilities through public issues or pull requests. Follow the private reporting instructions in [SECURITY.md](SECURITY.md).

## Getting Started

Create the repository-local environment and install development dependencies:

```bash
uv venv
uv sync --group dev
```

Create a branch for your changes. Keep changes focused, add tests for behavioral changes, and preserve backward compatibility for the public contracts unless the change intentionally updates their documented version.

Run the checks before submitting a pull request:

```bash
.venv/bin/python -m ruff check src/ tests/
.venv/bin/python -m ruff format --check src/ tests/
.venv/bin/python -m pytest
```

## Making Contributions

We welcome code, documentation, tests, and other improvements. Submit all changes through a pull request for review.

## Developer Certificate of Origin (DCO)

This project uses the [Developer Certificate of Origin](https://developercertificate.org/) to ensure that contributors have the right to submit their work.

You must sign your commits by adding the `--signoff` or `-s` option:

```bash
git commit -s -m "Add a capability contract"
```

This adds the following line to your commit message:

```text
Signed-off-by: Your Name <your.email@example.com>
```

This is a legally binding statement that you have the right to contribute the code.

By signing off your commits, you certify the following:

> Developer's Certificate of Origin 1.1
>
> By making a contribution to this project, I certify that:
>
> (a) The contribution was created in whole or in part by me and I have the right to submit it under the open source license indicated in the file; or
>
> (b) The contribution is based upon previous work that, to the best of my knowledge, is covered under an appropriate open source license and I have the right under that license to submit that work with modifications, whether created in whole or in part by me, under the same open source license (unless I am permitted to submit under a different license), as indicated in the file; or
>
> (c) The contribution was provided directly to me by some other person who certified (a), (b) or (c) and I have not modified it.
>
> (d) I understand and agree that this project and the contribution are public and that a record of the contribution (including all personal information I submit with it, including my sign-off) is maintained indefinitely and may be redistributed consistent with this project or the open source license(s) involved.

## Code Review Process

All pull requests will be reviewed by the project maintainers. Reviews may include requested changes needed to meet style, compatibility, testing, performance, or architectural standards. Please be responsive to feedback and discuss design decisions in the pull request.

## Questions?

If you have questions about contributing, open an issue or ask in the pull request discussion.
