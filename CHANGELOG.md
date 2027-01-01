# Changelog

## [1.14.2](https://github.com/0elghati/nvcr/compare/v1.14.1...v1.14.2) (2027-01-01)


### Bug Fixes

* **ci:** give release-please more time to connect to GitHub ([#376](https://github.com/0elghati/nvcr/issues/376)) ([68bc4e7](https://github.com/0elghati/nvcr/commit/68bc4e7e20d62319b4af884e2929f927073e7d96))


### Performance Improvements

* **dcvcrt:** keep the two entropy decoders on separate cache lines ([#375](https://github.com/0elghati/nvcr/issues/375)) ([f0ac64d](https://github.com/0elghati/nvcr/commit/f0ac64d116e068847d390bbfe358ed6b5291f700))

## [1.14.1](https://github.com/0elghati/nvcr/compare/v1.14.0...v1.14.1) (2027-01-01)


### Performance Improvements

* **cuda:** cut waits, copies and conversions around the networks ([#373](https://github.com/0elghati/nvcr/issues/373)) ([a860c2c](https://github.com/0elghati/nvcr/commit/a860c2c08140baafc3a89d5dbc026ac70aa111ce))
* **cuda:** verify model files while CUDA starts and upload them without a copy ([#374](https://github.com/0elghati/nvcr/issues/374)) ([dc31aff](https://github.com/0elghati/nvcr/commit/dc31affdd33bbb9176dcdf6c3640847d95777c4f))
* **dcvcuf:** copy a decoded picture only when it is taken, and report the time of each stage ([#371](https://github.com/0elghati/nvcr/issues/371)) ([18a0d74](https://github.com/0elghati/nvcr/commit/18a0d7496f327a2ae069796146636bc8c917263a))

## [1.14.0](https://github.com/0elghati/nvcr/compare/v1.13.0...v1.14.0) (2026-12-29)


### Features

* **cuda:** run native DCVC-RT without TensorRT ([#358](https://github.com/0elghati/nvcr/issues/358)) ([41ff705](https://github.com/0elghati/nvcr/commit/41ff70577fcb44242e56c1f90a8cffe710b3c9be))
* **cuda:** run native DCVC-UF without TensorRT or LibTorch ([#362](https://github.com/0elghati/nvcr/issues/362)) ([15b29c6](https://github.com/0elghati/nvcr/commit/15b29c66943f7b60f6ad54c7f4cce7bdb668aeab))
* **vulkan:** decode the 8-bit models on the GPU of a phone ([#360](https://github.com/0elghati/nvcr/issues/360)) ([4edf7f0](https://github.com/0elghati/nvcr/commit/4edf7f0b3c561c612190f40184df399a497809ec))

## [1.13.0](https://github.com/0elghati/nvcr/compare/v1.12.0...v1.13.0) (2026-12-28)


### Features

* select, install and rebuild the 8-bit models for small devices ([#356](https://github.com/0elghati/nvcr/issues/356)) ([dd75857](https://github.com/0elghati/nvcr/commit/dd758577e757cbb0eccd602f5f03b1b18d450d4d))

## [1.12.0](https://github.com/0elghati/nvcr/compare/v1.11.0...v1.12.0) (2026-12-28)


### Features

* **cuda:** run exact streams on Jetson without TensorRT ([#352](https://github.com/0elghati/nvcr/issues/352)) ([a3d5461](https://github.com/0elghati/nvcr/commit/a3d54616aa1ccffb6d1c389eebdd02dbba1b0629))
* **numerics:** add the draft profile nvcr.fx.v2, with 8-bit weights and data ([#353](https://github.com/0elghati/nvcr/issues/353)) ([532915f](https://github.com/0elghati/nvcr/commit/532915fe127b70660e43e7e2d911ec75dc88d276))

## [1.11.0](https://github.com/0elghati/nvcr/compare/v1.10.0...v1.11.0) (2026-12-25)


### Features

* **dcvcrt:** freeze the exact stream format, and say so in the file ([#347](https://github.com/0elghati/nvcr/issues/347)) ([adb9744](https://github.com/0elghati/nvcr/commit/adb97440d5860060a083a9ac11adf5f1952583c4))
* **dcvcuf:** freeze the exact stream format ([#349](https://github.com/0elghati/nvcr/issues/349)) ([07b818d](https://github.com/0elghati/nvcr/commit/07b818d8225be74915f158bd9792a092b1b8fce1))
* **ffmpeg:** ship FFmpeg in the driver-only package, and test it in CI ([#348](https://github.com/0elghati/nvcr/issues/348)) ([faef429](https://github.com/0elghati/nvcr/commit/faef429fa27f9b5211270709cd9efff6a42858fd))

## [1.10.0](https://github.com/0elghati/nvcr/compare/v1.9.3...v1.10.0) (2026-12-25)


### Features

* **api:** encode live: bit rate, keyframes on request, earlier packets ([#338](https://github.com/0elghati/nvcr/issues/338)) ([1e785b2](https://github.com/0elghati/nvcr/commit/1e785b2fe82c57bb88f4c1e238b03bfc2a35bdb7))
* **bitstream:** read and write recordings from the library ([#345](https://github.com/0elghati/nvcr/issues/345)) ([77e6319](https://github.com/0elghati/nvcr/commit/77e6319d50e18c0ffa952c73b0acfeb37f7034c1))
* **codec:** recover from lost packets without a keyframe ([#341](https://github.com/0elghati/nvcr/issues/341)) ([a22a03d](https://github.com/0elghati/nvcr/commit/a22a03de163d4ceed6c5af688138230e32f76561))
* **cuda:** package and install NVCR for the NVIDIA driver alone ([#333](https://github.com/0elghati/nvcr/issues/333)) ([7e2cfec](https://github.com/0elghati/nvcr/commit/7e2cfecad541aa2bcf080afde1a07ef3a4006db6))
* **cuda:** run exact DCVC-RT and DCVC-UF without TensorRT ([#327](https://github.com/0elghati/nvcr/issues/327)) ([e77a3c8](https://github.com/0elghati/nvcr/commit/e77a3c8b8c4df640cec6183badc6822acaae12fd))


### Bug Fixes

* **dcvcrt:** refuse picture sizes the decoder refuses under nvcr.fx.v1 ([#328](https://github.com/0elghati/nvcr/issues/328)) ([fb51e95](https://github.com/0elghati/nvcr/commit/fb51e95409d326bca7763de47df737cd68964337))
* **dcvcrt:** round decoded chroma to the nearest under nvcr.fx.v1 ([#336](https://github.com/0elghati/nvcr/issues/336)) ([01fadcf](https://github.com/0elghati/nvcr/commit/01fadcfdb385744de903272edec3304280025fdc))
* **dcvcuf:** refuse native picture sizes that might not decode on TensorRT ([#335](https://github.com/0elghati/nvcr/issues/335)) ([880159a](https://github.com/0elghati/nvcr/commit/880159a367890423deb86246e33922b685e6d025))
* **install:** check a new installation offline, and explain what fails ([#325](https://github.com/0elghati/nvcr/issues/325)) ([187aae0](https://github.com/0elghati/nvcr/commit/187aae0997553a875162b359897dd4dc1f5485ac))


### Performance Improvements

* **codec:** write smaller exact streams at the same quality ([#337](https://github.com/0elghati/nvcr/issues/337)) ([9b991f8](https://github.com/0elghati/nvcr/commit/9b991f81b00090ea77aaedb84974e90418171f5e))
* **cuda:** sleep while the GPU works, and copy decoded pictures once ([#343](https://github.com/0elghati/nvcr/issues/343)) ([3003a27](https://github.com/0elghati/nvcr/commit/3003a272d34dbe3ba17193865d6dba5ff653d01f))
* **dcvcrt:** code small frames with one entropy coder ([#339](https://github.com/0elghati/nvcr/issues/339)) ([e1fbb9d](https://github.com/0elghati/nvcr/commit/e1fbb9d3dd0dafd4ea7828d3d96f56b748cdb1ac))

## [1.9.3](https://github.com/0elghati/nvcr/compare/v1.9.2...v1.9.3) (2026-12-24)


### Bug Fixes

* **dcvcuf:** hash files in a way Python 3.10 knows ([#323](https://github.com/0elghati/nvcr/issues/323)) ([08827ad](https://github.com/0elghati/nvcr/commit/08827ad3e093651ae56df975bf3b41a2680ceeeb))


### Performance Improvements

* **dcvcuf:** run exact DCVC-UF and keyframes without waiting for the CPU ([#321](https://github.com/0elghati/nvcr/issues/321)) ([cf7af91](https://github.com/0elghati/nvcr/commit/cf7af91e2556e4b3856e2b91c5baf0812a5e5c5f))
* start sessions x3 to x8 times as fast ([#320](https://github.com/0elghati/nvcr/issues/320)) ([1b8ccec](https://github.com/0elghati/nvcr/commit/1b8ccecb6983d0c9ef45efe3aff74a56df301688))

## [1.9.2](https://github.com/0elghati/nvcr/compare/v1.9.1...v1.9.2) (2026-12-24)


### Performance Improvements

* **fx:** run the exact stages on NVCR's own CUDA kernels ([#317](https://github.com/0elghati/nvcr/issues/317)) ([562528e](https://github.com/0elghati/nvcr/commit/562528e00106a23b5dd679b7e7bd3f492f9fc947))

## [1.9.1](https://github.com/0elghati/nvcr/compare/v1.9.0...v1.9.1) (2026-12-24)


### Bug Fixes

* **cli:** count the closing GPU wait in benchmark timings ([#313](https://github.com/0elghati/nvcr/issues/313)) ([f09321a](https://github.com/0elghati/nvcr/commit/f09321a28a65c8ec0a5ab1fb81582b8a674491cc))
* **cuda:** reject FP16 packs whose steps name missing tensors ([#316](https://github.com/0elghati/nvcr/issues/316)) ([bd68662](https://github.com/0elghati/nvcr/commit/bd686623eeb37ff3eb881526c97ca78987748895))


### Performance Improvements

* **dcvcrt:** run the networks as FP16 GPU programs ([#315](https://github.com/0elghati/nvcr/issues/315)) ([d2f13df](https://github.com/0elghati/nvcr/commit/d2f13df6d644ede58c5fcfe22a6a9f87cac6514f))

## [1.9.0](https://github.com/0elghati/nvcr/compare/v1.8.0...v1.9.0) (2026-12-24)


### Features

* **ffmpeg:** add DCVC-UF and MLVC to the FFmpeg wrapper ([#312](https://github.com/0elghati/nvcr/issues/312)) ([a6c3a3c](https://github.com/0elghati/nvcr/commit/a6c3a3c5bef01cfa03c5c7de05ce7df6d5b782db))


### Bug Fixes

* **dcvcuf:** repeat keyframes and memory resets in every GOP ([#309](https://github.com/0elghati/nvcr/issues/309)) ([8f4abe5](https://github.com/0elghati/nvcr/commit/8f4abe50b568a1573688b36b36b13d0bd1ed3b65))


### Performance Improvements

* **artifacts:** build 720p and 1080p engines at optimization level 5 ([#308](https://github.com/0elghati/nvcr/issues/308)) ([d44ff6e](https://github.com/0elghati/nvcr/commit/d44ff6e38920eba5b54a19ba77142376415c6ec4))

## [1.8.0](https://github.com/0elghati/nvcr/compare/v1.7.0...v1.8.0) (2026-12-23)


### Features

* **api:** add a C interface to the codec sessions ([#306](https://github.com/0elghati/nvcr/issues/306)) ([6ddeef5](https://github.com/0elghati/nvcr/commit/6ddeef50db059152c41dd068169c9620fffefdb7))
* **bitstream:** Write compact predicted units and sequence records ([#303](https://github.com/0elghati/nvcr/issues/303)) ([4ef352a](https://github.com/0elghati/nvcr/commit/4ef352aeab1495e338b7eeb9ca22244a975e583e))
* **dcvcrt:** Leave near-zero-scale latents out of native streams ([#302](https://github.com/0elghati/nvcr/issues/302)) ([6821d53](https://github.com/0elghati/nvcr/commit/6821d53eac626e9c4228b43fdeca4fba92291779))
* **release:** check bitrate against the reference before a release ([#300](https://github.com/0elghati/nvcr/issues/300)) ([b850087](https://github.com/0elghati/nvcr/commit/b850087b4888c67b46b46bd84e6093b0fe9dd9e3))


### Bug Fixes

* **dcvcrt:** Round decoded chroma instead of truncating it ([#301](https://github.com/0elghati/nvcr/issues/301)) ([ecedc0b](https://github.com/0elghati/nvcr/commit/ecedc0b8fcadab5427f6cd38dc82a5de025eb6b7))
* **installer:** Install the newest release that has this platform's package ([#298](https://github.com/0elghati/nvcr/issues/298)) ([955a3e4](https://github.com/0elghati/nvcr/commit/955a3e41425855b833108a45a9db23e4eb19a84d))
* **measurement:** upsample the reference's chroma on the device ([#299](https://github.com/0elghati/nvcr/issues/299)) ([c558429](https://github.com/0elghati/nvcr/commit/c55842902df573b9438de9ce1ab4e399bf3e7443))


### Performance Improvements

* **dcvcrt:** convert I-frame output on the GPU ([#297](https://github.com/0elghati/nvcr/issues/297)) ([c3a51ab](https://github.com/0elghati/nvcr/commit/c3a51ab2d3b8abda8119e2db09072e44aec238d8))

## [1.7.0](https://github.com/0elghati/nvcr/compare/v1.6.0...v1.7.0) (2026-12-18)


### Features

* **release:** publish nvcr.fx.v1 and DCVC-UF engine bundles ([#256](https://github.com/0elghati/nvcr/issues/256)) ([cc9fcc1](https://github.com/0elghati/nvcr/commit/cc9fcc158b79978201e36f9ed16cda4ac6cf9f40))


### Performance Improvements

* **fx:** tile and thread the nvcr.fx.v1 CPU executor ([#296](https://github.com/0elghati/nvcr/issues/296)) ([1a02b46](https://github.com/0elghati/nvcr/commit/1a02b46b69d782b8ba4f866551895b1f8706c667))

## [1.6.0](https://github.com/0elghati/nvcr/compare/v1.5.1...v1.6.0) (2026-11-14)


### Features

* **codec:** codecs declare the numerics profiles they run under ([#248](https://github.com/0elghati/nvcr/issues/248)) ([84f6cf4](https://github.com/0elghati/nvcr/commit/84f6cf47d298b84efdec2db8f8def18600787f4f))
* **dcvcrt:** DCVC-RT under the nvcr.fx.v1 exact profile on TensorRT and ONNX Runtime CPU ([#252](https://github.com/0elghati/nvcr/issues/252)) ([14ae8dc](https://github.com/0elghati/nvcr/commit/14ae8dc03fdcf745ce2147e8552552812a4739e8))
* **dcvcuf:** DCVC-UF under the nvcr.fx.v1 exact profile on TensorRT and ONNX Runtime CPU ([#254](https://github.com/0elghati/nvcr/issues/254)) ([8680ab9](https://github.com/0elghati/nvcr/commit/8680ab90f0a9ab89a5131e0da0c4c6db92075f9b))

## [1.5.1](https://github.com/0elghati/nvcr/compare/v1.5.0...v1.5.1) (2026-11-12)


### Bug Fixes

* **release:** normalize target profile line endings so release checkouts stay clean ([#249](https://github.com/0elghati/nvcr/issues/249)) ([ccb2e83](https://github.com/0elghati/nvcr/commit/ccb2e83308510d77a27691a5ea8810ec4425e203))

## [1.5.0](https://github.com/0elghati/nvcr/compare/v1.4.1...v1.5.0) (2026-11-12)


### Features

* **amd:** environment prep runbook and probes for task [#224](https://github.com/0elghati/nvcr/issues/224) ([#239](https://github.com/0elghati/nvcr/issues/239)) ([af7958d](https://github.com/0elghati/nvcr/commit/af7958da00c2a7d6ed65d0d3b4f8aeeadd231d96))
* **dcvcrt:** exact numerics profile nvcr.intconv.v1 ([#246](https://github.com/0elghati/nvcr/issues/246)) ([0ffc362](https://github.com/0elghati/nvcr/commit/0ffc362880abf34c078a61c90d85845a0add9924))


### Bug Fixes

* **dcvcrt:** fail cleanly when entropy decoding desynchronizes ([#244](https://github.com/0elghati/nvcr/issues/244)) ([21162a7](https://github.com/0elghati/nvcr/commit/21162a79dcc5996819735fed6f5b66d9cf1aa202))

## [1.4.1](https://github.com/0elghati/nvcr/compare/v1.4.0...v1.4.1) (2026-11-05)


### Bug Fixes

* **docker:** build the amd64 image for TensorRT 10.9's GPU set ([#237](https://github.com/0elghati/nvcr/issues/237)) ([d7188ae](https://github.com/0elghati/nvcr/commit/d7188aec301ed07de1d6a9a2327df0b14488e850))

## [1.4.0](https://github.com/0elghati/nvcr/compare/v1.3.0...v1.4.0) (2026-11-05)


### Features

* **dcvcuf:** DCVC-UF codec with native fused and TensorRT execution ([#214](https://github.com/0elghati/nvcr/issues/214)) ([163441e](https://github.com/0elghati/nvcr/commit/163441e92b3415474ae6aabd4bc47820fc55aa8b))
* **mlvc:** run MLVC on TensorRT and publish its engine bundles ([#219](https://github.com/0elghati/nvcr/issues/219)) ([f5065ad](https://github.com/0elghati/nvcr/commit/f5065adb1d8c88c45d2fef77a10d4852699d1de5))
* **mlvc:** TensorRT engine bundles for the standard MLVC models ([#220](https://github.com/0elghati/nvcr/issues/220)) ([6783604](https://github.com/0elghati/nvcr/commit/67836041e3c1a3c720a6f8ec8052662c88c2d097))

## [1.3.0](https://github.com/0elghati/nvcr/compare/v1.2.0...v1.3.0) (2026-11-03)


### Features

* Integrate MLVC Neural video codec ([#209](https://github.com/0elghati/nvcr/issues/209)) ([9c93583](https://github.com/0elghati/nvcr/commit/9c93583038402adf8300043bccfed3e0a1b8ac98))
* **mlvc:** Snapdragon QNN speed, codec provider settings and graph cache ([#212](https://github.com/0elghati/nvcr/issues/212)) ([1a31ae5](https://github.com/0elghati/nvcr/commit/1a31ae51dc11da126b3457281e0b8066b32840be))

## [1.2.0](https://github.com/0elghati/nvcr/compare/v1.1.0...v1.2.0) (2026-11-02)


### Features

* **provider:** add ONNX Runtime provider with host DCVC-RT backend ([#206](https://github.com/0elghati/nvcr/issues/206)) ([c214669](https://github.com/0elghati/nvcr/commit/c2146695e3e123d1fd2d765fd8dcad5d081842fe))
* **provider:** Add SnapDragon QNN provider ([#207](https://github.com/0elghati/nvcr/issues/207)) ([e25db3d](https://github.com/0elghati/nvcr/commit/e25db3d8a30001013d6a140c19c4e13b67dd0352))

## [1.1.0](https://github.com/0elghati/nvcr/compare/v1.0.8...v1.1.0) (2026-10-26)


### Features

* integrate provider-session runtime architecture ([#173](https://github.com/0elghati/nvcr/issues/173)) ([3ecddde](https://github.com/0elghati/nvcr/commit/3ecdddefd26efbda72cb81be903dc749a2ed28ac))

## [1.0.8](https://github.com/0elghati/nvcr/compare/v1.0.7...v1.0.8) (2026-10-14)


### Bug Fixes

* laptop common timing ([#168](https://github.com/0elghati/nvcr/issues/168)) ([1db6df3](https://github.com/0elghati/nvcr/commit/1db6df3293f4ac705a38de848bb43f4f64e0eac6))
* rtx3050 portability measurements ([#167](https://github.com/0elghati/nvcr/issues/167)) ([9631102](https://github.com/0elghati/nvcr/commit/96311021776b9f5863017f8eb1bc506e330470c1))

## [1.0.7](https://github.com/0elghati/nvcr/compare/v1.0.6...v1.0.7) (2026-09-30)


### Bug Fixes

* Peer review measurement statistics ([#158](https://github.com/0elghati/nvcr/issues/158)) ([a444fb6](https://github.com/0elghati/nvcr/commit/a444fb62e5351930d6c7a388b527acb7ad8da46e))
* retain licence notices in engine bundles ([#165](https://github.com/0elghati/nvcr/issues/165)) ([ae9828d](https://github.com/0elghati/nvcr/commit/ae9828d61d90353144cecaec7f1ed56aaf3cf21e))

## [1.0.6](https://github.com/0elghati/nvcr/compare/v1.0.5...v1.0.6) (2026-08-17)


### Bug Fixes

* **experiments:** Rerun experiment on Jetson Orin Nano Super ([#144](https://github.com/0elghati/nvcr/issues/144)) ([bb87acc](https://github.com/0elghati/nvcr/commit/bb87acc7c74a4d6963a4b0072d1ac1b6d571bcf3))
* Rerun on RTX 3050 ([#140](https://github.com/0elghati/nvcr/issues/140)) ([592517a](https://github.com/0elghati/nvcr/commit/592517ad5419d82c36a04dc47679db984e327914))
* **results:** retain codec throughput only ([#143](https://github.com/0elghati/nvcr/issues/143)) ([d30f628](https://github.com/0elghati/nvcr/commit/d30f628f4a3581d634b0b69ffa90a15d891425de))

## [1.0.5](https://github.com/0elghati/nvcr/compare/v1.0.4...v1.0.5) (2026-08-14)


### Bug Fixes

* **citation:** Put publishable version ([#138](https://github.com/0elghati/nvcr/issues/138)) ([1b466b3](https://github.com/0elghati/nvcr/commit/1b466b3e3a53fade3618edf74489cb967f71a4e8))

## [1.0.4](https://github.com/0elghati/nvcr/compare/v1.0.3...v1.0.4) (2026-08-14)


### Bug Fixes

* Update citation version ([#136](https://github.com/0elghati/nvcr/issues/136)) ([ff4557a](https://github.com/0elghati/nvcr/commit/ff4557a8b2934c1a26706880268750ec73c35ab9))

## [1.0.3](https://github.com/0elghati/nvcr/compare/v1.0.2...v1.0.3) (2026-08-14)


### Bug Fixes

* made runs from same commit ([#134](https://github.com/0elghati/nvcr/issues/134)) ([ab0e46c](https://github.com/0elghati/nvcr/commit/ab0e46c6c55c54d0193d9b1aee35840b1856a6b5))

## [1.0.2](https://github.com/0elghati/nvcr/compare/v1.0.1...v1.0.2) (2026-08-14)


### Bug Fixes

* removed obsolete tests ([#132](https://github.com/0elghati/nvcr/issues/132)) ([2129603](https://github.com/0elghati/nvcr/commit/212960301a2409fa27d5f0210f73e82a7df1de5a))

## [1.0.1](https://github.com/0elghati/nvcr/compare/v1.0.0...v1.0.1) (2026-08-14)


### Bug Fixes

* **docker:** prioritize immutable version tags ([#130](https://github.com/0elghati/nvcr/issues/130)) ([6581917](https://github.com/0elghati/nvcr/commit/65819177495c5ecf9d15c9ca8d6ed81bc0e82a34))

## [1.0.0](https://github.com/0elghati/nvcr/compare/v0.22.0...v1.0.0) (2026-08-14)


### ⚠ BREAKING CHANGES

* better documentation for human onboarding ([#125](https://github.com/0elghati/nvcr/issues/125))

### Features

* better documentation for human onboarding ([#125](https://github.com/0elghati/nvcr/issues/125)) ([01dd69d](https://github.com/0elghati/nvcr/commit/01dd69de6be53023667d953e7927f28d24402d32))
* run on rtx 3050 laptop machine ([#126](https://github.com/0elghati/nvcr/issues/126)) ([09c443e](https://github.com/0elghati/nvcr/commit/09c443e7757a12d6d90cdd8fe4dd5314b159b7ae))


### Bug Fixes

* fix wrong metadata for run summary ([#129](https://github.com/0elghati/nvcr/issues/129)) ([ecb10e4](https://github.com/0elghati/nvcr/commit/ecb10e44a2df82744461745e8f55fa4cb26f1b76))
* update Citation.cff ([#128](https://github.com/0elghati/nvcr/issues/128)) ([cc11425](https://github.com/0elghati/nvcr/commit/cc11425ee0f1f470c1adc18d27795eb3fd1e758a))

## [0.22.0](https://github.com/0elghati/nvcr/compare/v0.21.0...v0.22.0) (2026-08-11)


### Features

* auto detect & download profile files before running benchmark ([#123](https://github.com/0elghati/nvcr/issues/123)) ([27f6077](https://github.com/0elghati/nvcr/commit/27f60770890c3c86dd7f0076604b5563404cf006))

## [0.21.0](https://github.com/0elghati/nvcr/compare/v0.20.0...v0.21.0) (2026-08-11)


### Features

* docker windows for benchmark ([#121](https://github.com/0elghati/nvcr/issues/121)) ([109d8b6](https://github.com/0elghati/nvcr/commit/109d8b6405fd7e6254b0b613cbb3703ea4c95d86))

## [0.20.0](https://github.com/0elghati/nvcr/compare/v0.19.1...v0.20.0) (2026-08-11)


### Features

* docker benchmark windows ([#119](https://github.com/0elghati/nvcr/issues/119)) ([bddd050](https://github.com/0elghati/nvcr/commit/bddd050105f8356056ff96064325a7cb3dfe0ce4))

## [0.19.1](https://github.com/0elghati/nvcr/compare/v0.19.0...v0.19.1) (2026-08-11)


### Bug Fixes

* **docker:** removed AWS cli v2 ([#117](https://github.com/0elghati/nvcr/issues/117)) ([e01f4a4](https://github.com/0elghati/nvcr/commit/e01f4a412a5925bcb5423afa7711e25deaa303f4))

## [0.19.0](https://github.com/0elghati/nvcr/compare/v0.18.2...v0.19.0) (2026-08-11)


### Features

* **ci:** automate rolling Docker release tags ([#114](https://github.com/0elghati/nvcr/issues/114)) ([68bfe71](https://github.com/0elghati/nvcr/commit/68bfe7121b462991151e0c5ac9e2d5878405e5aa))


### Bug Fixes

* **assets:** Fix 5060 engine bundles ([#116](https://github.com/0elghati/nvcr/issues/116)) ([9d8de35](https://github.com/0elghati/nvcr/commit/9d8de3503c9558180582b21c29e797e2258c4410))

## [0.18.2](https://github.com/0elghati/nvcr/compare/v0.18.1...v0.18.2) (2026-08-11)


### Bug Fixes

* **docs:** add README citation and Docker links ([#112](https://github.com/0elghati/nvcr/issues/112)) ([e344d71](https://github.com/0elghati/nvcr/commit/e344d7153e6fd7ed5b18907fddc26afaee8eddea))

## [0.18.1](https://github.com/0elghati/nvcr/compare/v0.18.0...v0.18.1) (2026-08-11)


### Bug Fixes

* **docs:** document release-worthy commits ([#110](https://github.com/0elghati/nvcr/issues/110)) ([7c701f9](https://github.com/0elghati/nvcr/commit/7c701f9a4481c29eaf2d26d014632e8f25891d48))

## [0.18.0](https://github.com/0elghati/nvcr/compare/v0.17.0...v0.18.0) (2026-08-10)


### Features

* **artifacts:** Multi profile installation ([#105](https://github.com/0elghati/nvcr/issues/105)) ([8540159](https://github.com/0elghati/nvcr/commit/8540159598a38ce2629efdc9184d14bc77d79384))

## [0.17.0](https://github.com/0elghati/nvcr/compare/v0.16.0...v0.17.0) (2026-08-10)


### Features

* **ci:** Auto publish docker containers ([#102](https://github.com/0elghati/nvcr/issues/102)) ([70f6724](https://github.com/0elghati/nvcr/commit/70f6724aabb879ee4d7d92c5874354a1862c0bb7))

## [0.16.0](https://github.com/0elghati/nvcr/compare/v0.15.5...v0.16.0) (2026-08-10)


### Features

* **runner:** move to self-hosted runner for Jetson ([#100](https://github.com/0elghati/nvcr/issues/100)) ([cd3f5b6](https://github.com/0elghati/nvcr/commit/cd3f5b6e03435d2e6d463ded2db23f1db2090e99))

## [0.15.5](https://github.com/0elghati/nvcr/compare/v0.15.4...v0.15.5) (2026-08-10)


### Bug Fixes

* **cd:** fix binary for jetson ([#98](https://github.com/0elghati/nvcr/issues/98)) ([a1f0a29](https://github.com/0elghati/nvcr/commit/a1f0a290cdbd0d632483cd88101025d2a1116862))

## [0.15.4](https://github.com/0elghati/nvcr/compare/v0.15.3...v0.15.4) (2026-08-10)


### Bug Fixes

* **cd:** pass Jetson sysroot correctly to nvcc cross-compilation ([#96](https://github.com/0elghati/nvcr/issues/96)) ([0732176](https://github.com/0elghati/nvcr/commit/073217618d3db6f2d09a27e023732697fd9975c3))

## [0.15.3](https://github.com/0elghati/nvcr/compare/v0.15.2...v0.15.3) (2026-08-10)


### Bug Fixes

* **cd:** add missing deps ([#94](https://github.com/0elghati/nvcr/issues/94)) ([73dcaec](https://github.com/0elghati/nvcr/commit/73dcaecef4054907573bdf1974534ebf332b2c9a))

## [0.15.2](https://github.com/0elghati/nvcr/compare/v0.15.1...v0.15.2) (2026-08-10)


### Bug Fixes

* **cd:** another attempt to fix CD pipeline for AArch64 ([#92](https://github.com/0elghati/nvcr/issues/92)) ([8954ed7](https://github.com/0elghati/nvcr/commit/8954ed7f96ef407a902f5fbd2399246ffbfcbbe5))

## [0.15.1](https://github.com/0elghati/nvcr/compare/v0.15.0...v0.15.1) (2026-08-10)


### Bug Fixes

* **cd:** Craete Jetson (ARM) binary creation ([#90](https://github.com/0elghati/nvcr/issues/90)) ([070401a](https://github.com/0elghati/nvcr/commit/070401a2f4900507cdc7e9ac7c4fc5b75c13e1a1))

## [0.15.0](https://github.com/0elghati/nvcr/compare/v0.14.0...v0.15.0) (2026-08-09)


### Features

* **results:** add runtime comparison report generator ([#88](https://github.com/0elghati/nvcr/issues/88)) ([bc8c806](https://github.com/0elghati/nvcr/commit/bc8c8060dc3c3199aa1e65969b812a8e8c06903d))

## [0.14.0](https://github.com/0elghati/nvcr/compare/v0.13.0...v0.14.0) (2026-08-09)


### Features

* **experiments:** Ran experiments on RTX 4070 Desktop machine ([#86](https://github.com/0elghati/nvcr/issues/86)) ([395d08a](https://github.com/0elghati/nvcr/commit/395d08acf175bbaacb790104067ced147a83b167))

## [0.13.0](https://github.com/0elghati/nvcr/compare/v0.12.0...v0.13.0) (2026-08-08)


### Features

* **experiments:** new set of executions made on Jetson Orin machine ([#83](https://github.com/0elghati/nvcr/issues/83)) ([759c6c4](https://github.com/0elghati/nvcr/commit/759c6c466938cbbcf5be1032803aa4dc3bc33acd))

## [0.12.0](https://github.com/0elghati/nvcr/compare/v0.11.0...v0.12.0) (2026-08-08)


### Features

* isolate provider-managed runtime components ([#81](https://github.com/0elghati/nvcr/issues/81)) ([a1169ca](https://github.com/0elghati/nvcr/commit/a1169cacbbe3b8c3615244dbd882a22c83911514))

## [0.11.0](https://github.com/0elghati/nvcr/compare/v0.10.0...v0.11.0) (2026-08-07)


### Features

* **experiments:** Run on RTX 5060 Laptop ([#78](https://github.com/0elghati/nvcr/issues/78)) ([5aaeeba](https://github.com/0elghati/nvcr/commit/5aaeeba0c6722894f225dc02f186f9c2826deaf4))
* **experiments:** run on RTX3050 laptop ([#80](https://github.com/0elghati/nvcr/issues/80)) ([0398e3f](https://github.com/0elghati/nvcr/commit/0398e3f901c3a0a9768220dd8042c19aaef53bb7))

## [0.10.0](https://github.com/0elghati/nvcr/compare/v0.9.0...v0.10.0) (2026-08-07)


### Features

* measurement pipeline & rtx4070 measurement ([#76](https://github.com/0elghati/nvcr/issues/76)) ([aa16f20](https://github.com/0elghati/nvcr/commit/aa16f20f67cb48636aa5f004925696d69dd7bc9c))

## [0.9.0](https://github.com/0elghati/nvcr/compare/v0.8.2...v0.9.0) (2026-08-07)


### Features

* added RTX3050 profile ([#74](https://github.com/0elghati/nvcr/issues/74)) ([975a150](https://github.com/0elghati/nvcr/commit/975a150ba2fa55e8d41ffbe77eaefbafb1d562e1))
* artifact resolver provenance ([#68](https://github.com/0elghati/nvcr/issues/68)) ([4c0cf69](https://github.com/0elghati/nvcr/commit/4c0cf69ee6ccce621e11d36dcffeeb8110b013c9))
* evaluation evidence automation ([#73](https://github.com/0elghati/nvcr/issues/73)) ([fb80dca](https://github.com/0elghati/nvcr/commit/fb80dca933491de794c23bb93970908a062bcf61))


### Bug Fixes

* **artifacts:** separate engine profiles from components ([#70](https://github.com/0elghati/nvcr/issues/70)) ([cb582fe](https://github.com/0elghati/nvcr/commit/cb582fee21becc44d097a22dd7e0c741b60f87f1))

## [0.8.2](https://github.com/0elghati/nvcr/compare/v0.8.1...v0.8.2) (2026-08-05)


### Bug Fixes

* **docker:** Build amd64 CUDA 12.8 image for compiler GPU set ([#64](https://github.com/0elghati/nvcr/issues/64)) ([09ed9ac](https://github.com/0elghati/nvcr/commit/09ed9ac603a7daa72439d6ffadf6deacab230e18))

## [0.8.1](https://github.com/0elghati/nvcr/compare/v0.8.0...v0.8.1) (2026-08-05)


### Bug Fixes

* **installer:** relax desktop cuda engine catalog ([#62](https://github.com/0elghati/nvcr/issues/62)) ([d504cc1](https://github.com/0elghati/nvcr/commit/d504cc12204c9e23f001e01f45ea14d7a9e8254a))
* Relax desktop CUDA engine runtime matching ([#60](https://github.com/0elghati/nvcr/issues/60)) ([19586b3](https://github.com/0elghati/nvcr/commit/19586b3d5f00d6ceae3ccf9e0b575731bccc1c55))

## [0.8.0](https://github.com/0elghati/nvcr/compare/v0.7.0...v0.8.0) (2026-08-05)


### Features

* **artifacts:** add bounded TensorRT engine portability ([#55](https://github.com/0elghati/nvcr/issues/55)) ([038adc7](https://github.com/0elghati/nvcr/commit/038adc79a752c2f08286f134c5fefdeb61e5d6bb))
* **targets:** validate RTX 5060 Blackwell path ([#56](https://github.com/0elghati/nvcr/issues/56)) ([0ac426f](https://github.com/0elghati/nvcr/commit/0ac426fe5ecb213d33b7005abb31e3784bb74224))


### Performance Improvements

* record Orin sequence-GOP diagnostic ([#59](https://github.com/0elghati/nvcr/issues/59)) ([9239719](https://github.com/0elghati/nvcr/commit/9239719208d2e6679fde29a72f271b99a8411cbb))

## [0.7.0](https://github.com/0elghati/nvcr/compare/v0.6.0...v0.7.0) (2026-08-04)


### Features

* **artifacts:** add rolling engine catalog installer ([#49](https://github.com/0elghati/nvcr/issues/49)) ([e17f78e](https://github.com/0elghati/nvcr/commit/e17f78e67b02ffd587846c8b31c7964ddba2be67))
* **x86:** Rolling engine assets ([#51](https://github.com/0elghati/nvcr/issues/51)) ([446a6d5](https://github.com/0elghati/nvcr/commit/446a6d511488ddf33f6ef1393479531e91a796f9))

## [0.6.0](https://github.com/0elghati/nvcr/compare/v0.5.1...v0.6.0) (2026-08-03)


### Features

* add architecture-aware container runtime ([#47](https://github.com/0elghati/nvcr/issues/47)) ([8ccb6e3](https://github.com/0elghati/nvcr/commit/8ccb6e3c1709a33e77fcdd08beb41a1d200b451d))

## [0.5.1](https://github.com/0elghati/nvcr/compare/v0.5.0...v0.5.1) (2026-08-02)


### Performance Improvements

* **dcvcrt:** optimize Orin execution and validate fixed edge profiles ([#45](https://github.com/0elghati/nvcr/issues/45)) ([06397b3](https://github.com/0elghati/nvcr/commit/06397b337cdb4a88dc875ce6544408943610691f))

## [0.5.0](https://github.com/0elghati/nvcr/compare/v0.4.1...v0.5.0) (2026-07-30)


### Features

* **bench:** add warmed repeated resolution runs ([#35](https://github.com/0elghati/nvcr/issues/35)) ([e9f8a1e](https://github.com/0elghati/nvcr/commit/e9f8a1e55a11f1551b13ee02f9f26f3e5e82b8b5))
* **dcvcrt:** add four-resolution TensorRT profiles ([#42](https://github.com/0elghati/nvcr/issues/42)) ([200f31c](https://github.com/0elghati/nvcr/commit/200f31cc78a686cf2b0df0d37d8a1efd3cc9c95a))
* enhance dcvcrt device i decode performance ([#32](https://github.com/0elghati/nvcr/issues/32)) ([8b9f613](https://github.com/0elghati/nvcr/commit/8b9f613e6892e16b8e14b1e7c1866e39bb017e8c))


### Bug Fixes

* **dcvcrt:** preserve direct YUV reconstruction ([#37](https://github.com/0elghati/nvcr/issues/37)) ([d9975f4](https://github.com/0elghati/nvcr/commit/d9975f4e360160114b0046b2c564c1c941e32433))


### Performance Improvements

* **dcvcrt:** optimize I-frame decode staging ([#34](https://github.com/0elghati/nvcr/issues/34)) ([023f951](https://github.com/0elghati/nvcr/commit/023f951d39f6b8002e48ddaba3b9a4e0c675e542))

## [0.4.1](https://github.com/0elghati/nvcr/compare/v0.4.0...v0.4.1) (2026-07-29)


### Bug Fixes

* public install repo ([#29](https://github.com/0elghati/nvcr/issues/29)) ([83bb4f5](https://github.com/0elghati/nvcr/commit/83bb4f5f055e16718d7f4d59fd3d2fa104aedd7b))

## [0.4.0](https://github.com/0elghati/nvcr/compare/v0.3.0...v0.4.0) (2026-07-29)


### Features

* restructure dcvcrt backend & added support for 720p build ([#26](https://github.com/0elghati/nvcr/issues/26)) ([1361742](https://github.com/0elghati/nvcr/commit/1361742dc9789de0f0cb871493261f4bd7ba44fc))

## [0.3.0](https://github.com/0elghati/nvcr/compare/v0.2.3...v0.3.0) (2026-07-23)


### Features

* Project restructure ([#22](https://github.com/0elghati/nvcr/issues/22)) ([2417a79](https://github.com/0elghati/nvcr/commit/2417a79bf76ff718853d2919e0f295b828b74754))
* **runtime:** add scoped artifact validation and access-unit workflow ([#18](https://github.com/0elghati/nvcr/issues/18)) ([e6b8666](https://github.com/0elghati/nvcr/commit/e6b8666e3b02ea629fc5274b7a2b828d2d2d261e))

## [0.2.3](https://github.com/0elghati/nvcr/compare/v0.2.2...v0.2.3) (2026-07-22)


### Bug Fixes

* **ci:** pin transitive TensorRT apt dependencies ([#16](https://github.com/0elghati/nvcr/issues/16)) ([16bda86](https://github.com/0elghati/nvcr/commit/16bda867bed1e6696c428adb333fad588a6d1f84))

## [0.2.2](https://github.com/0elghati/nvcr/compare/v0.2.1...v0.2.2) (2026-07-22)


### Bug Fixes

* **ci:** release binary runtime deps ([#14](https://github.com/0elghati/nvcr/issues/14)) ([c3eec5c](https://github.com/0elghati/nvcr/commit/c3eec5c159f00fb697782e957d9379f7d77790c5))

## [0.2.1](https://github.com/0elghati/nvcr/compare/v0.2.0...v0.2.1) (2026-07-22)


### Bug Fixes

* **ci:** Pass repository path to fix release please issue ([#12](https://github.com/0elghati/nvcr/issues/12)) ([9c6d135](https://github.com/0elghati/nvcr/commit/9c6d13522d7949b86d158c02f68899d77e944910))

## [0.2.0](https://github.com/0elghati/nvcr/compare/v0.1.0...v0.2.0) (2026-07-22)


### Features

* document portable binary platform in quick start ([#9](https://github.com/0elghati/nvcr/issues/9)) ([ab1297a](https://github.com/0elghati/nvcr/commit/ab1297a410596797db28ac13ce5bda0826583a30))


### Bug Fixes

* add GitHub About section description ([#7](https://github.com/0elghati/nvcr/issues/7)) ([0e7759a](https://github.com/0elghati/nvcr/commit/0e7759abe60568b7050ecc12548b2193449373b3))
* **ci:** release please fix ([#11](https://github.com/0elghati/nvcr/issues/11)) ([86b0125](https://github.com/0elghati/nvcr/commit/86b01253ca6a28e38165cbcfd54a273496322711))

## [0.1.0](https://github.com/0elghati/nvcr/compare/v0.1.0...v0.1.0) (2026-07-22)


### Bug Fixes

* add GitHub About section description ([#7](https://github.com/0elghati/nvcr/issues/7)) ([0e7759a](https://github.com/0elghati/nvcr/commit/0e7759abe60568b7050ecc12548b2193449373b3))

## [0.1.0](https://github.com/0elghati/nvcr/compare/v0.1.0...v0.1.0) (2026-07-22)


### Features

* **build:** auto-detect CUDA/TensorRT toolchain and add portable multi-arch option ([f3d2984](https://github.com/0elghati/nvcr/commit/f3d2984799beeecd1cfc78fd619355fde38985ea))
* **dcvcrt:** implement TensorRT P-frame backend with device-stamped engine manifests ([02efea6](https://github.com/0elghati/nvcr/commit/02efea67e0a47fcae310b92f94da2cbf19ddf45a))
* **scripts:** add one-command install and platform auto-detection helpers ([d0f8b20](https://github.com/0elghati/nvcr/commit/d0f8b20fbc54e2f1bf03b530553311330f63d7e3))
* **scripts:** auto-tune DCVC-RT artifact pipeline and remove hardcoded paths ([1ed3ce2](https://github.com/0elghati/nvcr/commit/1ed3ce2338a3f7c1c114484de4422f7211a729f5))


### Bug Fixes

* bootstrap initial release-please PR ([#3](https://github.com/0elghati/nvcr/issues/3)) ([f99491e](https://github.com/0elghati/nvcr/commit/f99491e06760f24be765e53c6635bba5223b4e5e))

## Changelog

All notable changes to this project will be documented in this file.
