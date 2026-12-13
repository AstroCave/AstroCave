# AstroCave API: accounts, tokens and scripts

AstroCave (AC) has an HTTP API. The page uses the same API, and so does the advisor. This file explains how scripts
use it. You can also read the full description, with every endpoint and field, on the rig itself:

- `http(s)://<rig>:8080/api/docs` (interactive)
- `http(s)://<rig>:8080/api/openapi.json` (machine-readable)

## Accounts are off until the first admin is made

A new or updated rig behaves as it always has. It is open on the local network, or it asks for the shared web
password if one was set in Setup.

To turn accounts on, open **Settings → Accounts & connections → Users & API tokens** and make the first admin. This
works only while no account exists, and only from the observatory's own network (a private address, not a VPN's shared address range or
the internet). From then on, every `/api/` request needs a credential. The page asks you to sign in.

The credentials are:

| Credential | Who uses it | How it is sent |
|---|---|---|
| Page sign-in | people, in the browser | session cookie `acave_session` (HttpOnly, SameSite=Strict, 14 days) |
| Personal API token | scripts | `Authorization: Bearer acv_…` (in the header only, never the URL) |
| Shared web password / api.toml `[server] token` | older tools | works as before, as an admin |

Accounts are AstroCave's own, not users of the computer. They are kept in `<state_dir>/accounts.json` (mode 0600).
Passwords are stored as scrypt hashes; tokens and session ids are stored only as SHA-256 digests.

## Roles

| Role | Can do |
|---|---|
| `viewer` | Read only (GET): status, stats, reports, lists. It cannot read the reads that show secrets: phone-alert topics (`/api/notify`), settings exports, the remote roof's cameras and controls, and the account list. |
| `operator` | Everything a viewer can, plus changes: plans, follow-ups, dismissals, captures and the rest. It cannot do anything in the admin list below. |
| `admin` | Everything, including accounts, installs and update settings, Setup (gear, site, password), settings that hold keys or passwords (alerts, AI, NAS copy, weather station), the roof controller and the remote roof, pairing processing computers, and choosing the data drive. |

Every user can sign in and out, change their own password, and make or revoke their own tokens, whatever their role.

**Scripts never get around the safety rules.** Any request that moves the mount or the roof, or starts solar work,
needs exactly what it needs from the page: the user's own words (`words=`), the roof checks, the Sun checks, and
Home after a power loss. An operator or admin token changes none of that. Do not write scripts that supply those
words for the user.

## Making a token

1. Sign in on the page and open **Settings → Accounts & connections → Users & API tokens → My API tokens**.
2. Give the token a name (what uses it). You can also narrow its role (a `viewer` token for a stats script) and give
   it a number of days before it expires.
3. Copy the token. It starts with `acv_` and is shown only once.
4. Revoke it from the same list when it is no longer needed. It stops working at once.

A token cannot have more than its owner's role. If the owner's role is lowered, the token's role goes down with it.

The same steps over the API, signed in:

```
POST   /api/accounts/me/tokens        {"name": "stats", "role": "viewer", "expires_days": 90}
GET    /api/accounts/me/tokens
DELETE /api/accounts/me/tokens/{id}
```

## Examples

curl:

```sh
export AC=https://pier1.local:8080         # your rig
export AC_TOKEN=acv_...                    # from Settings; keep it out of shared files
curl -s -H "Authorization: Bearer $AC_TOKEN" "$AC/api/v1/status"
curl -s -H "Authorization: Bearer $AC_TOKEN" "$AC/api/v1/nights?limit=10"
```

If the rig uses its own certificate, add `--cacert astrocave-ca.crt`. You can download the certificate from
`/tls/astrocave-ca.crt`.

Python (standard library only):

```python
import json, os, urllib.request

AC = os.environ.get("AC", "http://pier1.local:8080")
TOKEN = os.environ["AC_TOKEN"]

def get(path):
    req = urllib.request.Request(AC + path, headers={"Authorization": "Bearer " + TOKEN})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.load(r)

st = get("/api/v1/status")
print(st["version"], "busy:" if st["busy"] else "idle", st["busy_why"])
print("plan", st["plan"]["state"], st["plan"]["current_target"], st["plan"]["frames_left"], "frames left")
for t in get("/api/v1/frames")["targets"][:10]:
    print(f'{t["target"]:<24} {t["frames_taken"]:>5} frames on {t["nights"]} nights ({t["first"]} to {t["last"]})')
```

## The stable reads: /api/v1/

The rest of `/api/` belongs to the page and changes along with it. Under `/api/v1/`, fields are only ever added,
never renamed or removed. Each answer has a model in `/api/docs`.

| Endpoint | What it gives |
|---|---|
| `GET /api/v1/status` | version, busy and why, mount (parked, tracking, slewing, alt/az), roof state, camera temperature (°C and °F) and cooler, plan brief (state, current target, frames left, projected end), update available |
| `GET /api/v1/plan` | the loaded plan: every target with its rows, frames done of total, rows done of total, which target is current |
| `GET /api/v1/nights?limit=30` | past plan runs from the night reports, newest first: date, how each ended, frames taken of planned, hours, targets |
| `GET /api/v1/frames?limit=200` | light frames per target over those nights (plan runs only), with the first and latest night |
| `GET /api/v1/weather` | the rig's own forecast now (cloud, temperature °C/°F, dew point, wind, seeing) and tonight (dark hours, clear stretches, rain, gusts), plus whether a plan is holding for weather |
| `GET /api/v1/transients` | transient jobs (state, progress, summary), discoveries (status, position), and survey targets with when each is due |

Reading these never moves anything. They ask the devices for no more than the page's own reads do. The weather read
fetches a new forecast at most once an hour, the same as the page.

## Signing in from a script (if a token is not wanted)

```
POST /api/auth/login   {"username": "...", "password": "..."}   -> sets the acave_session cookie
GET  /api/auth/me                                                 -> who you are: {accounts, signed_in, username, role, via}
POST /api/auth/logout
```

Tokens are better for scripts: a token can be narrowed and revoked without touching the password.

## Limits and errors

- **Failed sign-ins:** 5 failures in a minute for one username from one address locks that pair for a minute. Each
  further lock is twice as long, up to 15 minutes. 20 failures in a minute from one address, whatever the names, locks
  that address the same way. While locked, the answer is `429` with `Retry-After`. Every sign-in is written to the
  day record with the name and the address, never the password. Every refusal is written there too.
- `401`: no credential, or one that is not valid (expired, revoked, signed out).
- `403`: the credential is valid, but its role does not allow this request. The refusal is written to the day record.
- Poll politely. Once every 10-30 s is plenty for `/api/v1/status`. The rig is a small computer that is also running
  the night.
- Do not put tokens in URLs, in shared files or in reports. Revoke any token that may have leaked.

## For the processing computer and the advisor

These keep their own credentials and work as before. A paired processing computer has a key that opens only what
processing needs. The advisor's internal key opens its allowlist in `assistant/actions.py`, which now includes reading
`/api/v1/`.
