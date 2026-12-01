"""Download bounded original-image samples using Mendeley's public metadata."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile

SOURCES = ("jnp9tmyrt6", "5mc3s86982", "b4nrw5hyyc")
DOMAINS = dict(zip(SOURCES, ("India / controlled Alphonso", "Pakistan / grading studio",
                             "India / MangoDHDS white-background capture")))


def fetch(url, limit):
    data = subprocess.check_output(["curl", "-fsSL", "--max-time", "50",
                                    "--max-filesize", str(limit), url])
    if len(data) > limit:
        raise ValueError(f"Size limit exceeded for {url}")
    return data


def acquire(identifier, output):
    url = f"https://data.mendeley.com/public-api/datasets/{identifier}"
    metadata = json.loads(fetch(url, 2_000_000))
    license_info = metadata["data_licence"]
    if metadata["version"] != 1 or not any(key in json.dumps(license_info) for key in ("by/4.0", "CC BY 4.0")):
        raise ValueError(f"Unexpected version or license on {identifier}: {license_info}")
    folder = output/identifier
    folder.mkdir()
    if identifier == "b4nrw5hyyc":
        picks = [f for f in metadata["files"] if f["filename"] in
                 ("Anthracnose.zip", "Healthy.zip", "Stem End Rot.zip", "Labels.csv", "README.txt")]
    else:
        picks = []
        groups = {}
        for source in metadata["files"]:
            groups.setdefault(source.get("folder_id"), []).append(source)
        for group in groups.values():
            ordered = sorted(group, key=lambda x:x["size"])
            picks.extend(ordered[:(5 if identifier=="jnp9tmyrt6" else 1)])
    records = []
    def download(item):
        data = fetch(item["content_details"]["download_url"], 9_000_000)
        checksum = hashlib.sha256(data).hexdigest()
        if checksum != item["content_details"]["sha256_hash"]:
            raise ValueError(f"Checksum mismatch on {item['filename']}")
        source = dict(filename=item["filename"], archive_or_file_sha256=checksum,
                      url=item["content_details"]["download_url"], folder_id=item.get("folder_id"))
        if item["filename"].endswith(".zip"):
            with ZipFile(io.BytesIO(data)) as archive:
                entries = sorted((name for name in archive.namelist()
                                  if name.lower().endswith((".jpg",".jpeg",".png"))))
                for index in (0, len(entries)//3, 2*len(entries)//3, len(entries)-1):
                    name = entries[index]
                    image = archive.read(name)
                    local = f"{Path(item['filename']).stem}_{index:03d}_{Path(name).name}"
                    (folder/local).write_bytes(image)
                    yield dict(**source, file=local, original_member=name, publisher_label=Path(item["filename"]).stem,
                               sha256=hashlib.sha256(image).hexdigest())
        else:
            file = f"{item['id'][:8]}_{Path(item['filename']).name}"
            (folder/file).write_bytes(data)
            yield dict(**source, file=file, publisher_label=None, sha256=checksum)
    errors=[]
    with ThreadPoolExecutor(max_workers=5) as pool:
        futures=[pool.submit(lambda item:list(download(item)), item) for item in picks]
        for item, future in zip(picks, futures):
            try:
                records.extend(future.result())
            except Exception as exc:
                errors.append(dict(filename=item["filename"], error=str(exc)))
    (folder/"manifest.json").write_text(json.dumps(dict(
        dataset=metadata["name"], doi=metadata["doi"]["id"], domain=DOMAINS[identifier],
        contributors=metadata["contributors"], license=license_info, files=records, errors=errors),
        ensure_ascii=False,indent=2)+"\n")
    print(identifier,len(records),errors,flush=True)
    if not records:
        raise RuntimeError(f"No files downloaded for {identifier}")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda source:acquire(source,args.output),SOURCES))
