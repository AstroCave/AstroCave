# Contributing to AstroCave

Thank you for helping. AstroCave runs real telescopes, so the bar is simple: **a change must never move
equipment unexpectedly, and it must come with tests.**

## Before you start

- **Bugs:** open an issue with your hardware (Pi model or mini PC, mount, camera, focuser, power box), the
  AstroCave version (shown at the foot of the web page), what you did, what happened and what you expected.
  Attach the relevant part of the day record (Activity → Export) if you can. **Remove your site's latitude,
  longitude and any addresses first.**
- **Features:** open an issue to discuss it before writing a large change.
- **Security problems:** do not open a public issue. See [SECURITY.md](SECURITY.md).

## Making a change

1. Fork the repository and create a branch from `main`.
2. Keep the change focused: one fix or feature per pull request.
3. Run the off-device tests; none of them need a Pi or real hardware:

   ```bash
   brew install bats-core shellcheck          # macOS; apt install bats shellcheck on Linux
   shellcheck -x phase1/provision.sh phase1/verify.sh phase1/lib/*.sh phase1/steps/*.sh
   bats tests/phase1 tests/phase2 tests/phase3 tests/phase4
   python3 -m unittest discover -s tests/phase2
   (cd tests/phase3 && python3 -m unittest discover -s .)
   (cd tests/phase4 && python3 -m unittest discover -s .)
   ```

4. Add tests for what you changed. Simulated devices live beside the tests (a fake INDI server, PHD2 server,
   mount, cameras, focuser, filter wheel and power box), so motion and device logic can be tested safely.
5. Describe in the pull request what you tested, and on what hardware if any.

## Rules that are not negotiable

- **Motion safety.** Anything that can slew, park, home or flip a mount must keep the existing guards
  (park position, horizon and roof checks). Never weaken them to make a test pass.
- **No location in anything shared.** No latitude, longitude, town names or addresses in code, tests, sample
  data, screenshots or logs.
- **No secrets.** Never commit keys, tokens, passwords, notification topics or certificates.
- **Equipment is found by USB id and handshake, never by a fixed port.**
- **Licence.** By contributing you agree that your contribution is licensed under the GNU General Public
  License version 3, the licence of this project (see [LICENSE](LICENSE)). Bundled data keeps its own
  licence (see [NOTICE.md](NOTICE.md)).

## Style

- Python: standard library first; type hints; clear names; no new dependency without a reason in the PR.
- Shell: `set -euo pipefail`, passes `shellcheck -x`.
- Messages shown to users: plain English, say what happened and what to do next.
