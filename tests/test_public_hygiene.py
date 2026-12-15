"""The public repository carries no site paths, home or temporary directories, or the user names it must not name
(hepsimlib.testing.sitepaths; names are given by their SHA-256 only)."""

from pathlib import Path

from hepsimlib.testing import sitepaths

ROOT = Path(__file__).resolve().parents[1]
# lower-case SHA-256 of the account names that must not appear (written as hashes so this file names nobody)
USER_NAME_HASHES = frozenset({
    "4baf0263de48597ccb579ba119bb6d2f8fea4bba418326f375a4853462ab82fa",
    "05436ea5391c8a9c46f09d1200e8669806543032d865c86649dfacc9293603f4",
})


def test_no_site_paths_or_user_names():
    hits = sitepaths.check_site_paths(ROOT, sitepaths.patterns(USER_NAME_HASHES))
    assert not hits, "\n".join(hits)
