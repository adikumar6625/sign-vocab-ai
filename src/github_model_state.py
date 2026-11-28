import base64
import json
import re
from os import environ
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

import numpy as np


class GitHubModelState:
    def __init__(self, repository, branch, token):
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", repository):
            raise ValueError("SIGN_STATE_REPO must be a GitHub owner/repository name.")
        self._api = f"https://api.github.com/repos/{repository}"
        self._branch = branch
        self._token = token
        repository_info = self._request(
            self._api,
            missing_message="GitHub could not see the private repository (404). "
            "Check SIGN_STATE_REPO and give the token access to that repository.",
        )
        if repository_info.get("private") is not True:
            raise ValueError("The repository used for saved signs must be private.")
        self._request(
            f"{self._api}/branches/{quote(branch, safe='')}",
            missing_message="GitHub could not read the storage branch (404). "
            "Check SIGN_STATE_BRANCH and give the token Contents read and write access.",
        )

    @classmethod
    def from_environment(cls):
        repository = environ.get("SIGN_STATE_REPO")
        token = environ.get("SIGN_STATE_TOKEN")
        if not repository and not token:
            return None
        if not repository or not token:
            raise ValueError("Set both SIGN_STATE_REPO and SIGN_STATE_TOKEN.")
        return cls(repository, environ.get("SIGN_STATE_BRANCH", "model-state"), token)

    def _request(self, url, payload=None, *, allow_missing=False, missing_message=None):
        request = Request(
            url,
            data=json.dumps(payload).encode("utf-8") if payload is not None else None,
            headers={
                "Authorization": f"Bearer {self._token}",
                "Accept": "application/vnd.github+json",
                "Content-Type": "application/json",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "sign-vocabulary",
            },
            method="PUT" if payload is not None else "GET",
        )
        try:
            with urlopen(request, timeout=10) as response:
                return json.load(response)
        except HTTPError as error:
            if error.code == 404:
                if allow_missing:
                    return None
                if missing_message:
                    raise OSError(missing_message) from None
            if payload is not None and error.code in (409, 422):
                raise OSError("GitHub rejected the update. Retry saving or check the state branch settings.") from None
            raise OSError(f"Could not access saved signs on GitHub (HTTP {error.code}).") from None
        except URLError:
            raise OSError("Could not connect to GitHub model storage.") from None

    def load(self):
        query = urlencode({"ref": self._branch})
        record = self._request(f"{self._api}/contents/sign-model.json?{query}", allow_missing=True)
        if record is None:
            return None, None
        return json.loads(base64.b64decode(record["content"])), record["sha"]

    def save(self, model, version):
        serializable = {
            **model,
            "prototypes": {
                label: [np.asarray(vector).tolist() for vector in vectors]
                for label, vectors in model["prototypes"].items()
            },
        }
        encoded = json.dumps(serializable, separators=(",", ":"), allow_nan=False).encode("utf-8")
        payload = {
            "message": "Save updated sign vocabulary",
            "content": base64.b64encode(encoded).decode("ascii"),
            "branch": self._branch,
        }
        if version is not None:
            payload["sha"] = version
        self._request(f"{self._api}/contents/sign-model.json", payload)
