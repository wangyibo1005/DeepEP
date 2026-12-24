#!/usr/bin/env python3
"""从清华 PyPI 镜像下载构建依赖，再用当前 Python 的 pip 离线安装。"""

import argparse
import hashlib
from html.parser import HTMLParser
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import urldefrag, urljoin, urlsplit

ROOT = Path(__file__).resolve().parents[3]
REQUIREMENTS = ROOT / "requirements-build.txt"
WHEELS = ROOT / "dist" / "tuna-wheels"
MIRROR = "https://pypi.tuna.tsinghua.edu.cn"
# Transitive requirements for build and wheel on Python >= 3.11.
EXTRA_WHEELS = ("packaging==25.0", "pyproject_hooks==1.2.0")


class Index(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "a" and "href" in attrs and "data-yanked" not in attrs:
            self.links.append(attrs["href"])


def fetch(url):
    # Python on some Ascend hosts is built without _ssl. Let curl handle HTTPS.
    return subprocess.check_output(
        [
            "curl",
            "-q",
            "-fsSL",
            "--proto",
            "=https",
            "--retry",
            "3",
            "--connect-timeout",
            "15",
            "--max-time",
            "120",
            url,
        ]
    )


def download(pin):
    match = re.fullmatch(r"([\w.-]+)==([\w.]+)", pin)
    if not match:
        raise SystemExit(f"需要精确版本的纯 Python 依赖，无法处理 {pin!r}")
    name, version = match.groups()
    project = re.sub(r"[-_.]+", "-", name).lower()
    filename = f"{project.replace('-', '_')}-{version}-py3-none-any.whl"
    page = f"{MIRROR}/simple/{project}/"
    print(f"检查 {pin}", flush=True)
    index = Index()
    index.feed(fetch(page).decode())
    for link in index.links:
        url, fragment = urldefrag(urljoin(page, link))
        if not url.startswith(MIRROR + "/") or not urlsplit(url).path.endswith("/" + filename):
            continue
        digest = fragment.removeprefix("sha256=")
        if not re.fullmatch(r"sha256=[0-9a-f]{64}", fragment):
            raise SystemExit(f"{filename} 缺少 SHA-256 校验值")
        path = WHEELS / filename
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            return
        data = fetch(url)
        if hashlib.sha256(data).hexdigest() != digest:
            raise SystemExit(f"{filename} SHA-256 校验失败，已停止安装")
        path.write_bytes(data)
        return
    raise SystemExit(f"在 {page} 未找到 {filename}，请检查镜像同步状态及代理返回内容")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-only", action="store_true", help="只下载和校验，不安装")
    args = parser.parse_args()
    if sys.version_info < (3, 11):
        parser.error("请使用构建 MegaMoE 的 Python 3.11 或更高版本")
    WHEELS.mkdir(parents=True, exist_ok=True)
    for line in REQUIREMENTS.read_text(encoding="utf-8").splitlines() + list(EXTRA_WHEELS):
        pin = line.partition("#")[0].strip()
        if pin:
            download(pin)
    print(f"构建依赖已校验，目录为 {WHEELS}", flush=True)
    if not args.download_only:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-index",
                "--find-links",
                str(WHEELS),
                "--only-binary=:all:",
                "-r",
                str(REQUIREMENTS),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
