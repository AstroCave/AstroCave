"""The rig's API, with this computer's key (it opens only processing)."""
from __future__ import annotations

import json
import urllib.error
import urllib.request


class Rig:
    def __init__(self, url: str, key: str = "") -> None:
        self.url, self.key = url.rstrip("/"), key

    def api(self, path: str, body: dict | None = None, timeout: float = 60, method: str | None = None) -> dict:
        h = {"Content-Type": "application/json"}
        if self.key:
            h["Authorization"] = "Bearer " + self.key
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode() if body is not None else None,
                                     headers=h, method=method or ("POST" if body is not None else "GET"))
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:300]
            e.close()
            try:
                detail = json.loads(detail).get("detail", detail)
            except ValueError:
                pass
            raise RigError(e.code, str(detail)) from None


    # the rig's stack jobs: a file from the rig's data folder, and a result file back
    def get_file(self, rel: str, dest, timeout: float = 600) -> int:
        import urllib.parse  # noqa: PLC0415
        req = urllib.request.Request(self.url + "/api/gallery/file?" + urllib.parse.urlencode({"path": rel}),
                                     headers={"Authorization": "Bearer " + self.key} if self.key else {})
        n = 0
        tmp = str(dest) + ".part"
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    n += len(chunk)
        except urllib.error.HTTPError as e:
            raise RigError(e.code, e.read().decode(errors="replace")[:200]) from None
        import os  # noqa: PLC0415
        os.replace(tmp, dest)
        return n

    def put_result(self, jid: str, name: str, token: str, data: bytes, timeout: float = 600) -> dict:
        import urllib.parse  # noqa: PLC0415
        h = {"Content-Type": "application/octet-stream"}
        if self.key:
            h["Authorization"] = "Bearer " + self.key
        q = urllib.parse.urlencode({"name": name, "token": token})
        req = urllib.request.Request(f"{self.url}/api/processing/jobs/{jid}/file?{q}", data=data, headers=h, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            raise RigError(e.code, e.read().decode(errors="replace")[:200]) from None


    def put_sign_file(self, rid: str, name: str, data: bytes, timeout: float = 900) -> dict:
        """The signed release copy (or its provenance) back to the rig, beside the picture."""
        import urllib.parse  # noqa: PLC0415
        h = {"Content-Type": "application/octet-stream"}
        if self.key:
            h["Authorization"] = "Bearer " + self.key
        q = urllib.parse.urlencode({"name": name})
        req = urllib.request.Request(f"{self.url}/api/sign/requests/{rid}/file?{q}", data=data, headers=h, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            raise RigError(e.code, e.read().decode(errors="replace")[:200]) from None


class RigError(Exception):
    def __init__(self, code: int, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code, self.detail = code, detail
