# Publishing CarlaBEV

The first candidate is `0.9.0`. For each new release, update `pyproject.toml`,
the package `__version__`, and `uv.lock` together.

The distributions include the Apache-2.0 license, PythonRobotics MIT notice,
and [Town01 asset notice](../CarlaBEV/assets/Town01/NOTICE). Keep all three
with both artifacts.

Use a PyPI maintainer account with a verified email and two-factor authentication.

Configure a pending GitHub Trusted Publisher in
[PyPI](https://pypi.org/manage/account/publishing/). Use project
`carlabev`, owner `danielmtzbarba`, repository `carlabev-env`, and workflow
`release.yml` with environment `pypi`. The GitHub environment allows version
tags to deploy. The publish job uses GitHub OIDC for authentication.

1. Merge the release preparation after PR CI passes, then wait for CI to pass
   on the merged commit on `main`.
2. Publish a stable GitHub Release with tag `v0.9.0` on the merged commit.
   The workflow builds the wheel and source distribution, checks their metadata,
   tests both with pip, and uploads them to PyPI.
3. Verify the release page and install it in a clean Python 3.12+ environment.

   ```bash
   python -m pip install carlabev==0.9.0
   carlabev run sim --control idle --episodes 1 --max-episode-duration-s 0.2 --no-log
   ```

Use a new version for any replacement artifacts.
