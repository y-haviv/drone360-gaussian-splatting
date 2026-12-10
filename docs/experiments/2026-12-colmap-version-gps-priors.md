# Experiment: newer COLMAP mapper and GPS position priors (December 2026)

## Question

The structure-from-motion step (COLMAP) is where a flight either works or fails, and where the path can drift.
Two ideas were tested:

1. **A newer COLMAP mapper.** The pipeline uses COLMAP 3.9.1 (through nerfstudio). COLMAP 3.11.1 has a newer
   incremental mapper and a `pose_prior_mapper`.
2. **GPS position priors.** The drone's own position (from the `.OSV` telemetry) is written into the COLMAP
   database as a soft prior for every image (standard deviation 1 m), so the mapper is pulled towards the
   recorded path instead of only fitting the images.

## Method (a fair A/B test)

Script: `colmap4_prior.py` (experiment script, kept outside the package).

- Start from a finished run. Copy its COLMAP database: **the same features, the same image pairs and the same
  verified matches** as the 3.9.1 run.
- Run the 3.11.1 mapper twice on that copy: `plain` (`colmap mapper`) and `prior` (`colmap pose_prior_mapper`
  with the telemetry priors). Only the mapper differs between the three results.
- Hand the largest model to the normal pipeline (same principal-point refinement, nerfstudio conversion,
  30k-iteration splatfacto training, evaluation and telemetry comparison).

COLMAP 4.2.1 was tried first, but its own sequential matcher paired about 4x fewer images on these crops and
its mapper registered only 10-52% of a flight that 3.9.1 registers fully, so the comparison was moved to
3.11.1, which reads the 3.9.1 database unchanged.

## Results

| Flight | 3.9.1 (pipeline) | 3.11.1 plain | 3.11.1 + GPS priors |
|---|---|---|---|
| `_0002` straight line, 1.8 s | 184/184, 0.52 m | 184/184, same | 184/184, same |
| `_0003` climb, 1.8 s | 28.65 dB, 2.52 m | **31.02 dB, 0.25 m** | **31.23 dB, 0.25 m** |
| `_0001` straight line, 0.6 s (dense) | 672/672, 34.64 dB | **2.5% registered (fails)** | **5.4% registered (fails)** |
| garage, 0.9 s | 27.56 dB, 0.43 m | 1278/1280, bent path: 24.95 dB, 4.11 m | 27.59 dB, 0.43 m |

dB = held-out PSNR; m = RMS distance between the camera path and the telemetry path.

- On `_0003` (frames 1.8 s apart) the newer mapper alone gives +2.4 dB and a 10x smaller path error. The GPS priors
  add only +0.2 dB (within run-to-run noise: the one bad view of the plain run is a training artifact, a dark
  semi-transparent layer in front of the camera, not a pose error).
- On `_0001` (dense frames, 0.6 s apart) the newer mapper fails: it restarts the model dozens of times and
  images that see over a thousand 3D points still fail to register. The priors do not rescue it.
- On the garage the plain newer mapper bends the path (-2.6 dB, 4.1 m from the telemetry); with the priors it
  returns exactly the 3.9.1 result.
- The `_0003` gain can also be had with 3.9.1 by using denser frames (0.9 s: 31.98 dB, 0.25 m).

<img src="../images/drone360_colmap_versions_psnr.png" width="520">

**Garage camera path vs telemetry, COLMAP 3.11.1 without (left) and with (right) the GPS priors.** Without them
the end of the path flies off by up to 15 m; with them it follows the telemetry (0.43 m RMS, as COLMAP 3.9.1).

<img src="../images/drone360_garage_colmap311_plain_vs_priors.png" width="760">

## Conclusion

- **No mapper version is better on every flight.** The pipeline keeps COLMAP 3.9.1.
- **GPS priors work as a safety net** (they removed the bend on the garage) but did not improve quality on any
  flight where 3.9.1 already worked, and did not save a flight the newer mapper could not reconstruct.
- The weak point is not solved by a different COLMAP version; denser frames (with the automatic retry already in
  the pipeline) remain the most reliable fix.
