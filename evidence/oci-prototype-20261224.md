# OCI registry against GitHub Releases for model bundles (2026-12-24)

A disposable test for [issue 284](https://github.com/0elghati/nvcr/issues/284), on one machine
with a registry on localhost. Nothing was uploaded, and the published releases are unchanged.

**Recommendation: stay with GitHub Releases, and publish the new model directories there under
names that never change their content.** OCI works and is safe, but its one large gain, shared
content, disappears with the bundles that depend on the GPU and picture size.

- **TensorRT bundles share a lot.** With shared layers, a second picture size of DCVC-RT
  costs 304 MB instead of 696.
- **Model directories share nothing with each other.** They serve all sizes and every GPU from
  Ampere on, so there is one per codec: 261 MB for DCVC-RT and 313 MB for DCVC-UF. Layers then
  only help updates: 123 MB instead of 261 when the FP16 pack changes. Two files on a release
  do the same.
- **ORAS cannot continue a stopped layer.** After a break at 60 % it fetched 64 to 100 % again.
  Downloads from GitHub Releases continue where they stopped.

Not tested: a hosted registry. See [what is missing](#not-tested).

## Setup

- Ryzen 7 5800X, 16 threads, Ubuntu 24.04, shared with CI and other work (load 6 to 22
  during the runs), so times are rough. Byte counts are exact.
- [ORAS](https://github.com/oras-project/oras/releases/tag/v1.5.0) 1.5.0 and
  [CNCF Distribution](https://github.com/distribution/distribution/releases/tag/v3.1.5) 3.1.5,
  both checked against their published SHA-256.
- A proxy between client and registry counts bytes and limits downloads to 2 Gbit/s.
- [`scripts/oci_prototype.py`](../scripts/oci_prototype.py) does everything. DCVC-RT ran three times, DCVC-UF
  twice, 2 to 3 minutes each on the busy machine.

| Material | Files | As one `.tar.gz` |
|---|---:|---:|
| DCVC-RT model directory (`nvcr.cuda-bundle.v1`) | 294 MB | 261 MB |
| DCVC-RT TensorRT bundle, RTX 4070, 1080p / 720p | 796 / 796 MB | 697 / 696 MB |
| DCVC-UF model directory | 343 MB | 313 MB |
| DCVC-UF TensorRT bundle, RTX 4070, 1080p / 720p | 1043 / 1039 MB | 918 / 908 MB |

The bundles are packed by `package_engine_bundle.sh`, as for a release. They have the FP16 pack,
which the published ones do not have yet (574 MB for DCVC-RT at 1080p).

## Layout

| Object | Media type | Content |
|---|---|---|
| Catalogue | OCI image index, `application/vnd.nvcr.catalog.v1` | Every artifact with its annotations |
| Artifact | OCI image manifest, `application/vnd.nvcr.model.v1` or `.engine.v1` | Annotations and layers |
| Config | `application/vnd.nvcr.<kind>.config.v1+json` | The bundle's own manifest with the digest of its files |
| Layers | `application/vnd.nvcr.<layer>.v1.tar+gzip` | `programs`, `fp16`, `tables`, `licenses`, `manifest`; engines also `native-programs` and `plans` |
| Provenance | `application/vnd.nvcr.provenance.v1`, attached with `subject` | Upstream commit, digest of every file |

- **Identity** is the manifest's digest. Tags such as `model` or `catalog` are names only.
- **Annotations** (`io.github.0elghati.nvcr.*`) name codec, model, numerics, target, hardware
  compatibility, compute capability, CUDA, TensorRT, profile, and smallest and largest picture.
  They are in the manifest and again in the catalogue, so one request of 3 kB describes everything.
- **Licences are a layer.** The policy wants them with every bundle, and a normal pull
  leaves attachments behind.
- **The lists of digests are a layer of their own.** They change with any file and would otherwise
  give the plans a new digest too.

"Single" below is one archive as one layer; "layered" is the table above.

## Size

| MB | DCVC-RT single | Layered | DCVC-UF single | Layered |
|---|---:|---:|---:|---:|
| Registry after the model | 261 | 261 | 313 | 313 |
| + earlier version of the model | 261 | 123 | – | – |
| + 1080p TensorRT bundle | 697 | 436 | 918 | 605 |
| + 720p TensorRT bundle | 696 | 304 | 908 | 595 |
| Total | 1914 | 1124 | 2139 | 1513 |

Releases need as much as "single". Uploads send what is stored plus a few kB.

All six picture sizes for one GPU, counted by the digest of each file, before compression:
DCVC-RT 4.76 GB, of which 46 % is repeated; DCVC-UF 6.23 GB, 28 % repeated.

## Downloads

| Received, MB | DCVC-RT single | Layered | DCVC-UF single | Layered |
|---|---:|---:|---:|---:|
| Model, empty cache | 261 | 261 | 313 | 313 |
| Bundle, empty cache | 697 | 697 | 918 | 918 |
| Same bundle again | 0 | 0 | 0 | 0 |
| Second picture size | 696 | 304 | 908 | 595 |
| Bundle, model already there | 697 | 436 | 918 | 605 |
| Model after a new FP16 pack | 261 | 123 | – | – |

Seconds at 2 Gbit/s, the fastest of three runs for DCVC-RT and of two for DCVC-UF:

| | DCVC-RT, today's client | Single | Layered | DCVC-UF, today's client | Single | Layered |
|---|---:|---:|---:|---:|---:|---:|
| Bundle, empty cache | 3.5 | 3.4 | 2.8 | 4.7 | 4.5 | 4.1 |
| Second picture size | as above | 3.4 | 1.5 | as above | 4.4 | 2.8 |
| Same bundle again | as above | 0.5 | 0.3 | as above | 0.7 | 0.5 |
| Model after a new FP16 pack | – | 1.3 | 0.6 | – | – | – |
| Unpack and validate the bundle | 5.9 | 4.2 | 2.1 | 8.5 | 5.5 | 3.9 |

Today's client downloads the whole archive each time. Layers unpack faster because up to four are
unpacked at once.

The catalogue answers in 10 to 20 ms on localhost, 3 kB. Today's client asks GitHub's API for the
release first: 0.3 s and 54 kB from this machine, at most 60 times an hour without an account.

**Stopped at 60 % and repeated**

| Received on the second try, MB | DCVC-RT | DCVC-UF |
|---|---:|---:|
| `curl -C -`, archive | 279 | 367 |
| ORAS, single | 697 | 918 |
| ORAS, layered | 696 | 605 |
| ORAS, layered, one layer at a time | 443 | 848 |

ORAS keeps only finished layers, so the second try depends on which ones were done. The real
download from GitHub also continued: the 574 MB archive of `engine-assets-dcvcrt-fx` was stopped
once on purpose, and a second time when the workstation's network dropped. Each time
`curl -C -` fetched only the rest (HTTP 206), and the digest was right. It ran at about 14 MB/s,
at which 697 MB take 50 s, 304 MB 22 s and 123 MB 9 s. NVCR's installer does not use this yet: it
starts again from zero.

**Local space.** ORAS keeps its cache next to the pulled files, and both next to the installed
ones, so a bundle takes up to three times its size until the first two are deleted.

## Integrity and repeatability

- **Changed content is refused.** ORAS stops with "mismatched digest" for one changed byte in a
  layer of the registry, of the exported folder or of the local cache, and for a manifest changed
  on its way to the client. A damaged manifest in the registry's own storage is not served at all
  (error 500).
- **What arrives is what was packed:** every pulled layer has its packed digest, unpacked files equal
  the source by SHA-256, and the bundle passes `validate_engine_bundle`.
- **Same inputs, same digests:** all runs of a codec gave identical digests for every layer,
  manifest and catalogue.
- **But only with the same gzip.** Python's zlib compresses the same files to other bytes than
  GNU gzip at the same level, so a digest also pins the compressor. This holds for release
  archives too.

## Offline

`oras cp -r` writes an artifact with its provenance to a plain folder, and `oras pull
--oci-layout` installs from it without any network traffic. The folder has the size of
the download (697 MB) and keeps the same digest. A release archive with its checksum file does the
same job for one bundle; the folder is better for several, because it stores shared layers once.

## Today's publishing

Three weaknesses of `upload-engine-assets.yml`, and whether OCI would remove them:

| Weakness | With OCI | On Releases |
|---|---|---|
| A failed download of the catalogue is ignored (`\|\| true`), so the next catalogue lacks all old entries | Same mistake possible | Let the job fail unless the release has no catalogue |
| Two uploads at once: the later catalogue drops the other's entries | Same: the registry API moves a tag without comparing | A `concurrency` group in the workflow |
| `--clobber` replaces a file under the same name, so an old catalogue points at new bytes | Solved: old digests stay | The digest in the file name, and no replacing |

Clients reject file names they do not expect (`expected_asset_filename`), so the existing releases
must keep their names. The new model directories can start with better ones.

## Operation

| | GitHub Releases | GitHub Container Registry (from its documentation) |
|---|---|---|
| Price, public | Free, [no limit on total size or bandwidth](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases) | [Free for public packages](https://docs.github.com/en/billing/concepts/product-billing/github-packages); container storage and bandwidth "currently free", with a month's notice of changes |
| Limits | 1000 files per release, 2 GiB per file | [10 GB per layer, 10 minutes per upload](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry) |
| Download without account | Yes | Yes, once the package is made public; it starts private |
| Upload | The workflow's token | The workflow's token, or a classic personal access token |
| Fixed content | Not on rolling releases. [Immutable releases](https://docs.github.com/en/code-security/concepts/supply-chain-security/immutable-releases) lock files and tag after publication, so every update needs a new release. GitHub also reports each file's SHA-256 | By digest, always |
| Rollback | Upload the earlier catalogue | Move the tag to the earlier catalogue |
| Revocation | Delete the file, at any time | [Not alone after 5000 downloads](https://docs.github.com/en/packages/learn-github-packages/deleting-and-restoring-a-package); otherwise restorable for 30 days |
| Attachments | Files next to each other | Not documented. [A user reports](https://github.com/orgs/community/discussions/163029) that its referrers API finds none; clients then use extra tags |
| Client | `curl`, or Python alone | ORAS (6.6 MB), or our own client for tokens, manifests and layers |
| Outage | GitHub down: no new installs, installed bundles work | Same host, same effect |

The model licences (MIT, see [`MODEL_LICENSES.md`](../MODEL_LICENSES.md)) allow either host, with
the notices included.

## Recommendation

1. **Publish the model directories on GitHub Releases**, in a release of their own.
   - Put the digest in the file name and never replace a file.
   - Let the catalogue list several files per model. `programs` (137 MB for DCVC-RT) and `fp16`
     (123 MB) as separate files give OCI's saving on updates.
2. **Fix the two catalogue weaknesses** in the workflow. They exist on either host.
3. **Take over the capability fields** listed under [Layout](#layout) into the next catalogue version.
4. **Do not split or move the TensorRT bundles.** Layers would nearly halve the DCVC-RT ones, but
   the model directories replace them for exact streams.

Costs of this choice: no standard tool for mirrors, attachments or signatures, and no sharing
between TensorRT bundles. OCI is worth another look if NVCR keeps publishing bundles per GPU and size for
long, must serve private registries, or ships models as container volumes.

## Not tested

- **A hosted registry (phase 2):** transfer speed, anonymous limits, attachments and deletion on
  GitHub Container Registry. It needs a user's choice of host, name and visibility.
- Signatures, mirrors, and several uploads at once.
- MLVC, other GPUs, and running a codec from the pulled files. They are byte-identical to the source.

## Repeat

Download the two tools, check them, and pack two bundles of one codec, then:

```bash
python3 scripts/oci_prototype.py --oras ./oras --registry ./registry --work /tmp/nvcr-oci \
  --model <model directory> --old-model <earlier version> <1080p archive> <720p archive>
```

It needs about 20 times the size of an archive in free space and prints its results as JSON.
**To clean up,** delete the `--work` folder and the two tools. The registry stops with the script.
