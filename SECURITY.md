# Security policy

AstroCave controls equipment that can be damaged, or can damage property, if it moves unexpectedly. We take
reports seriously.

## Reporting a vulnerability

**Please do not open a public issue.** Use GitHub's private reporting instead:
**Security → Report a vulnerability** on this repository. Only the maintainers can see the report.

Include:
- the AstroCave version (shown at the foot of the web page) and your hardware;
- what an attacker could do, and from where (same network, hotspot, internet);
- steps to reproduce, if you have them.

Remove your site's location, addresses and any keys from logs before you send them.

We aim to acknowledge a report within 7 days and to tell you what we plan to do within 30 days.

## Scope

In scope:
- the web interface and API (`acave-api`), its sign-in, certificates and firewall rules;
- the provisioning scripts (phase 1–3) and what they install;
- anything that could start mount, roof or other equipment movement without the owner's action.

Out of scope:
- third-party software AstroCave installs unchanged (INDI, PHD2, ASTAP, the operating system). Please report
  those to their own projects.

## Design notes

- AstroCave is meant for a private network. Do not expose its web interface directly to the internet; use a
  VPN if you need remote access.
- Secrets are generated on each device at first boot and are never part of the code or the image.

## Supported versions

Only the latest release receives security fixes.
