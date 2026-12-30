# Releases and Support

## Versions and Release Notes

Exemplar uses calendar-style release tags (`vYY.MM.PP`, such as `v26.10.02`). The year and month identify a release line, with a final component for patch updates within that line. Some older tags omit the final component. CLI packages maintain their own versions.

[Public releases](https://github.com/dsx-ai-factory/exemplar-performance/releases) and [CHANGELOG](CHANGELOG) record release dates, changes, known issues, and support announcements. Use a published tag and record its commit for reproducible work. Maintainers tag the reviewed commit and publish its release notes on GitHub Releases.

## Support and Security

Exemplar supports the current release line and the immediately preceding release line; older release lines receive no further updates, fixes, or support. Consult the **End of Support** entries in [CHANGELOG](CHANGELOG) for the exact cutoff at each release, and check the README and recipe documentation at your chosen tag for supported hardware, schedulers, and software versions.

Report security issues privately using [SECURITY.md](SECURITY.md). Vulnerability response and remediation follow [NVIDIA PSIRT policies](https://www.nvidia.com/en-us/security/psirt-policies/).
