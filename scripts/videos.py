"""Download and upload the dataset videos (kept out of Git).

Videos are stored as files of the GitHub Release `data-videos` in this
(private) repository; eval/annotations/videos.csv lists them. Anyone who can
push to the repository can download and upload: the script reuses the GitHub
sign-in Git already has (Git Credential Manager), or GITHUB_TOKEN / GH_TOKEN.

  python scripts/videos.py status               what is registered, local, in the cloud
                                                (local "changed" = differs from the checksum in videos.csv)
  python scripts/videos.py pull                 download every missing or changed video
  python scripts/videos.py pull data2 data7     only these video_ids
  python scripts/videos.py push data/new.mp4 --id v010 --source-url https://youtu.be/...
                                                upload a video and register it in videos.csv

A row's `cloud` column is either `release:<file name>` (this repository's
Release) or any https link to the video file (e.g. a Google Drive share link
set to "anyone with the link"), which `pull` can download but `push` never writes.
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REGISTRY = ROOT / "eval" / "annotations" / "videos.csv"
TAG = "data-videos"
API = os.environ.get("VIDEOS_API", "https://api.github.com")
UPLOADS = os.environ.get("VIDEOS_UPLOADS", "https://uploads.github.com")
COLUMNS = ["video_id", "file_name", "source_url", "camera", "duration", "weather", "light", "north",
           "annotator", "status", "cloud", "size_mb", "sha256"]
CHUNK = 1 << 20


# ---------------------------------------------------------------- registry
def read_registry():
    if not REGISTRY.exists():
        return []
    with open(REGISTRY, newline="", encoding="utf-8-sig") as f:
        return [{k.strip(): (v or "").strip() for k, v in r.items() if k} for r in csv.DictReader(f)]


def write_registry(rows):
    cols = COLUMNS + [c for r in rows for c in r if c not in COLUMNS]
    cols = list(dict.fromkeys(cols))
    with open(REGISTRY, "w", newline="", encoding="utf-8-sig") as f:   # BOM so Excel shows Chinese correctly
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})


def local_path(row):
    return DATA / row["file_name"]


def sha256(path, label=None):
    h, done, size = hashlib.sha256(), 0, path.stat().st_size
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
            done += len(chunk)
            if label:
                progress(label + " checksum", done, size)
    return h.hexdigest()


def progress(label, done, total):
    pct = done * 100 // total if total else 100
    sys.stdout.write(f"\r  {label}: {done / 1e6:7.1f} / {total / 1e6:.1f} MB ({pct}%)   ")
    sys.stdout.flush()
    if done >= total:
        sys.stdout.write("\n")


# ---------------------------------------------------------------- GitHub access
def token():
    for var in ("GITHUB_TOKEN", "GH_TOKEN"):
        if os.environ.get(var):
            return os.environ[var]
    if shutil.which("gh"):
        r = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    # The same sign-in `git push` uses (Git Credential Manager on Windows).
    r = subprocess.run(["git", "credential", "fill"], input="protocol=https\nhost=github.com\n\n",
                       capture_output=True, text=True)
    for line in r.stdout.splitlines():
        if line.startswith("password="):
            return line.split("=", 1)[1]
    sys.exit("No GitHub sign-in found. Run `git pull` once (it asks you to sign in), "
             "or set GITHUB_TOKEN to a token that can read this repository.")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


def _ssl_context():
    """Certificates for HTTPS. Some Pythons on Windows (e.g. MSYS2) ship without a CA bundle, and
    antivirus / campus networks add their own root certificate, so besides the default store we
    also trust the Windows certificate store and the bundle that comes with Git for Windows."""
    ctx = ssl.create_default_context()
    try:
        import certifi
        ctx.load_verify_locations(certifi.where())
    except Exception:
        pass
    if os.name == "nt" or sys.platform in ("win32", "cygwin", "msys"):
        for store in ("ROOT", "CA"):
            try:
                for cert, enc, trust in ssl.enum_certificates(store):
                    if enc == "x509_asn":
                        try:
                            ctx.load_verify_locations(cadata=cert)
                        except ssl.SSLError:
                            pass
            except Exception:
                pass
        try:   # Pythons without ssl.enum_certificates (e.g. MSYS2): export the Windows store via PowerShell
            ps = ("Get-ChildItem Cert:\\CurrentUser\\Root,Cert:\\LocalMachine\\Root,Cert:\\LocalMachine\\CA "
                  "| ForEach-Object { '-----BEGIN CERTIFICATE-----'; "
                  "[Convert]::ToBase64String($_.RawData,'InsertLineBreaks'); '-----END CERTIFICATE-----' }")
            r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
                               capture_output=True, text=True, timeout=60)
            pem = r.stdout.replace("\r\n", "\n")
            for block in pem.split("-----END CERTIFICATE-----"):
                if "BEGIN CERTIFICATE" in block:
                    try:
                        ctx.load_verify_locations(cadata=block.strip() + "\n-----END CERTIFICATE-----\n")
                    except ssl.SSLError:
                        pass
        except Exception:
            pass
        git = shutil.which("git")
        candidates = [Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Git/mingw64/etc/ssl/certs/ca-bundle.crt"]
        try:
            g = Path(git).resolve()
            candidates += [g.parents[i] / "mingw64/etc/ssl/certs/ca-bundle.crt" for i in (1, 2)]
        except Exception:
            pass
        candidates.append(Path(sys.prefix) / "etc/ssl/certs/ca-bundle.crt")
        for c in candidates:
            if c.is_file():
                try:
                    ctx.load_verify_locations(str(c))
                except Exception:
                    pass
    return ctx


_https = urllib.request.HTTPSHandler(context=_ssl_context())
_opener = urllib.request.build_opener(NoRedirect, _https)


def call(method, url, tok, body=None, headers=None, follow=True):
    hdrs = {"Authorization": f"Bearer {tok}", "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "smartintelligence-videos"}
    hdrs.update(headers or {})
    data = json.dumps(body).encode() if isinstance(body, (dict, list)) else body
    req = urllib.request.Request(url, data=data, method=method, headers=hdrs)
    try:
        resp = _opener.open(req, timeout=120)
    except urllib.error.HTTPError as e:
        if e.code in (301, 302, 307, 308) and follow:
            return call(method, e.headers["Location"], tok, body, headers, follow)
        if e.code in (301, 302, 307, 308):
            return e
        raise
    return resp


def api_json(method, path, tok, body=None):
    with call(method, path if path.startswith("http") else API + path, tok, body) as r:
        raw = r.read()
        return json.loads(raw) if raw else None


def repo_name(tok):
    url = subprocess.run(["git", "-C", str(ROOT), "remote", "get-url", "origin"],
                         capture_output=True, text=True, check=True).stdout.strip()
    path = urllib.parse.urlparse(url).path if "://" in url else url.split(":", 1)[1]
    owner, name = path.strip("/").removesuffix(".git").split("/")[-2:]
    return api_json("GET", f"/repos/{owner}/{name}", tok)["full_name"]   # follows renames


def get_release(repo, tok, create=False):
    try:
        return api_json("GET", f"/repos/{repo}/releases/tags/{TAG}", tok)
    except urllib.error.HTTPError as e:
        if e.code != 404 or not create:
            if e.code == 404:
                return None
            raise
    print(f"Creating the release '{TAG}' that holds the videos ...")
    return api_json("POST", f"/repos/{repo}/releases", tok, {
        "tag_name": TAG, "name": "影片資料（data videos）", "prerelease": True,
        "body": "資料集影片存放處。用 `python scripts/videos.py pull` 下載、`push` 上傳；"
                "清單在 eval/annotations/videos.csv。請不要在這裡手動刪改檔案。"})


def assets(repo, rel, tok):
    out, page = {}, 1
    while True:
        batch = api_json("GET", f"/repos/{repo}/releases/{rel['id']}/assets?per_page=100&page={page}", tok)
        out.update({a["name"]: a for a in batch})
        if len(batch) < 100:
            return out
        page += 1


# ---------------------------------------------------------------- download
def download(url, dest, tok=None, label=""):
    """Stream url to dest via a .part file. GitHub asset downloads redirect to storage
    that must not receive the Authorization header, so redirects are followed by hand."""
    headers = {"Accept": "application/octet-stream"}
    for _ in range(5):
        if tok:
            resp = call("GET", url, tok, headers=headers, follow=False)
        else:
            resp = _opener_plain.open(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}),
                                      timeout=120)
        if getattr(resp, "code", 200) in (301, 302, 307, 308):
            url, tok = resp.headers["Location"], None
            continue
        break
    ctype = resp.headers.get("Content-Type", "")
    if "text/html" in ctype:
        sys.exit(f"  {label}: the link returned a web page, not a video. For Google Drive, share the file "
                 "as 'anyone with the link' and use the link of the file itself.")
    total = int(resp.headers.get("Content-Length") or 0)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    done = 0
    with resp, open(part, "wb") as f:
        while chunk := resp.read(CHUNK):
            f.write(chunk)
            done += len(chunk)
            progress(label, done, total or done)
    if total and done != total:
        sys.exit(f"  {label}: download stopped at {done} of {total} bytes; run pull again.")
    return part


_opener_plain = urllib.request.build_opener(_https)


def drive_direct(url):
    """Google Drive share link -> direct download link."""
    p = urllib.parse.urlparse(url)
    if "drive.google.com" not in p.netloc:
        return url
    q = urllib.parse.parse_qs(p.query)
    fid = q.get("id", [None])[0]
    if not fid and "/d/" in p.path:
        fid = p.path.split("/d/")[1].split("/")[0]
    return f"https://drive.usercontent.google.com/download?id={fid}&export=download&confirm=t" if fid else url


def from_git_history(row, dest):
    """Videos that used to be committed (before the move to the cloud) can still be
    restored from the Git history; used when the cloud copy is not there yet."""
    rel = f"data/{row['file_name']}"
    rev = subprocess.run(["git", "-C", str(ROOT), "rev-list", "-n", "1", "HEAD", "--", rel],
                         capture_output=True, text=True).stdout.strip()
    if not rev:
        return None
    for commit in (rev, rev + "^"):            # rev is the commit that deleted it, or the last that changed it
        r = subprocess.run(["git", "-C", str(ROOT), "show", f"{commit}:{rel}"], capture_output=True)
        if r.returncode == 0 and r.stdout:
            dest.parent.mkdir(parents=True, exist_ok=True)
            part = dest.with_name(dest.name + ".part")
            part.write_bytes(r.stdout)
            return part
    return None


def cmd_pull(args):
    rows = [r for r in read_registry() if not args.ids or r["video_id"] in args.ids]
    missing_ids = set(args.ids or []) - {r["video_id"] for r in rows}
    if missing_ids:
        sys.exit(f"Not in {REGISTRY.relative_to(ROOT)}: {', '.join(sorted(missing_ids))}")
    tok = repo = cloud_assets = None
    got = skipped = 0
    for r in rows:
        vid, dest, cloud = r["video_id"], local_path(r), r.get("cloud", "")
        if not cloud:
            print(f"- {vid}: not in the cloud yet (no 'cloud' entry), skipped")
            continue
        if dest.exists() and (not r.get("sha256") or sha256(dest) == r["sha256"]):
            skipped += 1
            continue
        print(f"- {vid} -> data/{r['file_name']}")
        if cloud.startswith("release:"):
            if tok is None:
                tok = token()
                repo = repo_name(tok)
                rel = get_release(repo, tok)
                cloud_assets = assets(repo, rel, tok) if rel else {}
            a = cloud_assets.get(cloud.split(":", 1)[1])
            if a:
                part = download(a["url"], dest, tok, vid)
            else:
                part = from_git_history(r, dest)
                if not part:
                    print(f"  {vid}: '{cloud}' is not in the release yet (was it pushed?), skipped")
                    continue
                print(f"  {vid}: not in the cloud yet; restored from the Git history")
        else:
            part = download(drive_direct(cloud), dest, None, vid)
        if r.get("sha256") and sha256(part) != r["sha256"]:
            part.unlink()
            sys.exit(f"  {vid}: checksum does not match videos.csv; the cloud copy differs. Ask whoever uploaded it.")
        os.replace(part, dest)
        got += 1
    print(f"Done: {got} downloaded, {skipped} already up to date.")


# ---------------------------------------------------------------- upload
class Reader:
    """File wrapper that reports upload progress."""

    def __init__(self, path, label):
        self.f, self.size, self.done, self.label = open(path, "rb"), path.stat().st_size, 0, label

    def read(self, n=-1):
        chunk = self.f.read(CHUNK if n is None or n < 0 else min(n, CHUNK))
        self.done += len(chunk)
        progress(self.label, self.done, self.size)
        return chunk

    def __len__(self):
        return self.size


def cmd_push(args):
    src = Path(args.file).resolve()
    if not src.is_file():
        sys.exit(f"No such file: {src}")
    vid = args.id
    if not vid.replace("_", "").replace("-", "").isalnum() or not vid.isascii():
        sys.exit("--id must be letters, digits, - or _ (e.g. v010)")
    rows = read_registry()
    row = next((r for r in rows if r["video_id"] == vid), None)
    if row and row.get("cloud") and not args.replace:
        sys.exit(f"{vid} is already in the cloud ({row['cloud']}). Use --replace to upload a new version.")
    try:
        rel_in_data = src.relative_to(DATA.resolve()).as_posix()
    except ValueError:
        rel_in_data = None
    file_name = args.file_name or (row or {}).get("file_name") or rel_in_data or src.name
    asset = f"{vid}{src.suffix.lower()}"

    digest = sha256(src, vid)
    tok = token()
    repo = repo_name(tok)
    rel = get_release(repo, tok, create=True)
    existing = assets(repo, rel, tok).get(asset)
    if existing:
        if not args.replace:
            sys.exit(f"'{asset}' already exists in the release. Use --replace to overwrite it.")
        api_json("DELETE", f"/repos/{repo}/releases/assets/{existing['id']}", tok)

    url = f"{UPLOADS}/repos/{repo}/releases/{rel['id']}/assets?name={urllib.parse.quote(asset)}"
    body = Reader(src, f"{vid} upload")
    for attempt in range(3):
        try:
            with call("POST", url, tok, body=body, headers={"Content-Type": "application/octet-stream",
                                                             "Content-Length": str(body.size)}) as r:
                json.loads(r.read())
            break
        except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
            if attempt == 2:
                sys.exit(f"Upload failed: {e}")
            print(f"\n  upload interrupted ({e}); retrying ...")
            time.sleep(3)
            body = Reader(src, f"{vid} upload")
            stale = assets(repo, rel, tok).get(asset)          # a failed upload can leave a broken file
            if stale:
                api_json("DELETE", f"/repos/{repo}/releases/assets/{stale['id']}", tok)

    if src.resolve() != (DATA / file_name).resolve():
        dest = DATA / file_name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copy2(src, dest)
    new = {"video_id": vid, "file_name": file_name, "cloud": f"release:{asset}",
           "size_mb": f"{src.stat().st_size / 1e6:.1f}", "sha256": digest}
    if args.source_url:
        new["source_url"] = args.source_url
    if row:
        row.update(new)
    else:
        rows.append({**new, "status": "todo"})
    write_registry(rows)
    print(f"Uploaded {asset} and registered {vid} in {REGISTRY.relative_to(ROOT)}.")
    print("Commit and push videos.csv so the others can pull it:")
    print(f'  git add "{REGISTRY.relative_to(ROOT).as_posix()}" && git commit -m "Add video {vid}" && git pull && git push')


def cmd_status(args):
    rows = read_registry()
    cloud_assets = None
    if any(r.get("cloud", "").startswith("release:") for r in rows) and not args.offline:
        try:
            tok = token()
            repo = repo_name(tok)
            rel = get_release(repo, tok)
            cloud_assets = assets(repo, rel, tok) if rel else {}
        except (urllib.error.URLError, SystemExit) as e:
            print(f"(could not reach GitHub: {e}; showing local state only)")
    print(f"{'video_id':10} {'local':8} {'cloud':10} file")
    changed = 0
    for r in rows:
        p = local_path(r)
        local = "missing"
        if p.exists():
            local = "ok" if not r.get("sha256") or sha256(p) == r["sha256"] else "changed"
        cloud = r.get("cloud", "")
        if not cloud:
            c = "-"
        elif cloud.startswith("release:"):
            c = "?" if cloud_assets is None else ("ok" if cloud.split(":", 1)[1] in cloud_assets else "missing")
        else:
            c = "link"
        print(f"{r['video_id']:10} {local:8} {c:10} data/{r['file_name']}")
        changed += local == "changed"
    if changed and args.check:
        sys.exit(f"{changed} local file(s) differ from the checksum in videos.csv.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("status", help="list videos and whether they are local / in the cloud")
    s.add_argument("--offline", action="store_true", help="do not contact GitHub")
    s.add_argument("--check", action="store_true", help="exit with an error if a local file differs from videos.csv")
    s.set_defaults(fn=cmd_status)
    s = sub.add_parser("pull", help="download missing or changed videos")
    s.add_argument("ids", nargs="*", help="video_ids to download (default: all)")
    s.set_defaults(fn=cmd_pull)
    s = sub.add_parser("push", help="upload a video and register it")
    s.add_argument("file")
    s.add_argument("--id", required=True, help="video_id, e.g. v010")
    s.add_argument("--file-name", help="path under data/ (default: the file's path under data/, or its name)")
    s.add_argument("--source-url", help="where the video came from (YouTube link etc.)")
    s.add_argument("--replace", action="store_true", help="overwrite the cloud copy")
    s.set_defaults(fn=cmd_push)
    args = ap.parse_args()
    try:
        args.fn(args)
    except urllib.error.HTTPError as e:
        hint = {401: "the GitHub sign-in was refused; run `git pull` to sign in again",
                403: "this account may not have write access, or GitHub is rate-limiting; try later",
                404: "the repository was not found with this sign-in (no access?)"}.get(e.code, "")
        sys.exit(f"\nGitHub answered {e.code} {e.reason}. {hint}")
    except urllib.error.URLError as e:
        sys.exit(f"\nCould not reach GitHub ({e.reason}). Check the network and try again.")


if __name__ == "__main__":
    main()
