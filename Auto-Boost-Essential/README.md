# Auto-Boost-Essential

Auto-Boost-Essential is the latest iteration of the Auto-Boost formula, streamlined and refined for greater convenience, speeds and boosting gains!

This encoding script is intended to be paired with my [SVT-AV1-Essential](https://github.com/nekotrix/SVT-AV1-Essential) encoder fork.  
SVT-AV1-Essential sports *excellent* quality consistency, but Auto-Boost-Essential offers *exceptional* consistency!

**Here is how it works:** the script runs a first encoder fast-pass, finds scenes based on the introduced keyframes, calculate metrics scores, automatically adjusts the CRF of scenes in order to increase quality consistency and then runs a final-pass with these adjustements.  

The quality metric at play is **XPSNR** (via multi-threaded `vs-zip`), delivering consistency on par with other amazing metrics like SSIMULACRA2 but at much higher speed.

### Dependencies

Before using Auto-Boost-Essential, you will need:
- [SVT-AV1-Essential](https://github.com/nekotrix/SVT-AV1-Essential/releases) (a build with FFMS2 input and quarter-step CRF support, placed in your PATH or the script's directory)
- Python 3.13 or newer
- [VapourSynth](https://pypi.org/project/VapourSynth/), [vsjetpack](https://pypi.org/project/vsjetpack/) (includes `vs-zip`), and `vapoursynth-ffms2`, all installable directly via `pip`:
  ```bash
  pip install vsjetpack vapoursynth-ffms2 --extra-index-url https://jaded-encoding-thaumaturgy.github.io/vs-wheels/simple
  ```

Alternatively, if you use [uv](https://docs.astral.sh/uv/), running `uv run Auto-Boost-Essential.py -i "my_video_file.mp4"` automatically creates an isolated environment with all Python and VapourSynth dependencies!

Arch users can still install via AUR if preferred:
```bash
yay -S svt-av1-essential-git vapoursynth-plugin-vsjetpack vapoursynth-plugin-vszip-git ffms2
```

### Usage

Auto-Boost-Essential can be considered a helper script, as all you need to do is provide an input video file and it will manage everything for you:
```bash
python Auto-Boost-Essential.py -i "my_video_file.mp4"
```

Even though the above command is sufficient to run the script, one may use additional parameters to tweak the experience, for instance:
| Parameter | Usage |
|-----------|-------|
| `--version` | Print script version |
| `--verbose` | Enable more verbosity [*Default: not active*] |
| `--input` | Video input filepath (original source file) |
| `--temp` | The temporary directory for the script to store files in [*Default: video input filename*] |
| `--no-boosting` | Runs the script without boosting (final encode only) [*Default: not active*] |
| `--resume` | Resume the process from the last (un)completed stage [*Default: not active*] |
| `--stage` | Select stage: 1 = fast encode, 2 = calculate metrics, 3 = generate zones, 4 = final encode [*Default: all*] |
| `--fast-speed` | Fast encode speed (Allowed: medium, fast, faster) [*Default: preset 10*] |
| `--final-speed` | Final encode speed (Allowed: slower, slow, medium, fast, faster) [*Default: slow*] |
| `--quality` | Base encoder --quality (Allowed: lower, low, medium, high, higher) [*Default: medium*] |
| `--aggressive` | More aggressive boosting [*Default: not active*] |
| `--unshackle` | Less restrictive boosting [*Default: not active*] |
| `--fast-params` | Custom fast encoding parameters |
| `--final-params` | Custom final encoding parameters |
| `--auto-fgs` | Enable SVT-AV1-Essential's automatic film grain synthesis [*Default: not active*] |

Yes, the script is even capable of resuming unfinished encodes like Av1an, and can also be run with boosting disabled if all you care is the convenience of a SVT-AV1-Essential wrapper.

### Known-issue

The encoding process can hang in the last dozen of frames for certain malformed sources.  
The recommended procedure as of now is: to first backup the ivf file, and to then try to resume with a limited set of parameters. When the issue is caused by the source being malformed, it is possible the encode is complete but the process isn't, in which case simply interrupt the process by hand and manually copy the ivf file wherever you want.  
Proper workarounds are actively being researched.

### Contribute

The script is open to contributions!  
Namely, I'm looking to improve the boosting logic to increase consistency further, with little to no additional performance implications.  
Code refactors for clean-up and fixes are also appreciated!

### Future

The following features are being considered:
- More robust error handling
- Making the CLI better looking

## Benchmarks:

|                    Metrics                    |                    Speed                    |
|-----------------------------------------------|---------------------------------------------|
| ![Metrics](benchmarks/food_soul_metrics.webp) |  ![Speed](benchmarks/food_soul_speed.webp)  |

*Speed may vary depending on your hardware configuration and source resolution.*

The above result is not necessarily best-case scenario. The selected sample contains grainless and grain-heavy scenes. Different (better?) gains are expected on your average clip, granted it contains more than one scene at a minimum!


*Join us over at [AV1 weeb edition](https://discord.gg/83dRFDFDp7)!*



