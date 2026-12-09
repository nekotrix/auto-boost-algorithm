#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.13"
# dependencies = [
#   "vsjetpack",
#   "vapoursynth-ffms2",
#   "rich",
# ]
# [[tool.uv.index]]
# url = "https://jaded-encoding-thaumaturgy.github.io/vs-wheels/simple"
# ///

# Requires manually installing:
# SVT-AV1-Essential (with FFMS2 & quarter-step CRF support):
#   https://github.com/nekotrix/SVT-AV1-Essential/releases
#   placed in your system PATH, current directory, or the script's directory.
# Python dependencies (`vsjetpack`, `vapoursynth`, `vapoursynth-vszip`, `vapoursynth-ffms2`, `rich`)
# are installed via pip/uv.

# Auto-Boost-Essential
# Copyright (c) Trix and contributors
# Thanks to the AV1 discord community members <3
#
#
# Permission is hereby granted, free of charge, to any person obtaining
# a copy of this software and associated documentation files (the "Software"),
# to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense,
# and/or sell copies of the Software, and to permit persons to whom the
# Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be
# included in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
# EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
# IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
# DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
# ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER 
# DEALINGS IN THE SOFTWARE.

from vstools import vs, core, clip_async_render
try:
    from vstools.functions.render.progress import FPSColumn
except ImportError:
    from vstools.functions.progress import FPSColumn
import vapoursynth as _vs
from rich.progress import Progress, TextColumn, BarColumn, TimeElapsedColumn, TimeRemainingColumn, SpinnerColumn
from rich.console import Console
from statistics import median
from math import log10, isinf
from pathlib import Path
import subprocess
import argparse
import platform
import shutil
import struct
import glob
import sys
import gc
import os
import re

ver_str = "v2.1"


def find_svt_binary() -> str:
    exe = "SvtAv1EncApp.exe" if platform.system() == "Windows" else "SvtAv1EncApp"
    for folder in (Path(__file__).resolve().parent, Path.cwd()):
        candidate = folder / exe
        if candidate.is_file():
            return str(candidate)
    return shutil.which(exe) or shutil.which("SvtAv1EncApp") or "SvtAv1EncApp"


svt_bin = find_svt_binary()

parser = argparse.ArgumentParser()
parser.add_argument("-s", "--stage", help = "Select stage: 1 = fast encode, 2 = calculate metrics, 3 = generate zones, 4 = final encode | Default: all", default=0)
parser.add_argument("-i", "--input", required=True, help = "Video input filepath (original source file)")
parser.add_argument("-t", "--temp", help = "The temporary directory for the script to store files in | Default: video input filename")
parser.add_argument("--fast-speed", help = "Fast encode speed (Allowed: medium, fast, faster) | Default: preset 10", default=None)
parser.add_argument("--final-speed", help = "Final encode speed (Allowed: slower, slow, medium, fast, faster) | Default: slow", default="slow")
parser.add_argument("--quality", help = "Base encoder --quality (Allowed: lower, low, medium, high, higher) | Default: medium", default="medium")
parser.add_argument("-a", "--aggressive", action='store_true', help = "More aggressive boosting | Default: not active")
parser.add_argument("-u", "--unshackle", action='store_true', help = "Less restrictive boosting | Default: not active")
parser.add_argument("--fast-params", help="Custom fast encoding parameters")
parser.add_argument("--final-params", help="Custom final encoding parameters")
parser.add_argument("-fg", "--auto-fgs", action='store_true', help="Enable SVT-AV1 automatic film grain synthesis | Default: not active")
parser.add_argument("--verbose", action='store_true', help = "Enable more verbosity | Default: not active")
parser.add_argument("-r", "--resume", action='store_true', help = "Resume the process from the last (un)completed stage | Default: not active")
parser.add_argument("-nb", "--no-boosting", action='store_true', help = "Runs the script without boosting (final encode only) | Default: not active")
parser.add_argument("-v", "--version", action='version', version = f"Auto-Boost-Essential {ver_str}")
parser.add_argument("--debug", action='store_true', help = "Checks the installation and provides relevant information for troubleshooting | Default: not active")

args = parser.parse_args()

stage = int(args.stage)
src_file = Path(args.input).resolve()
if platform.system() == 'Windows':
    src_file = type(src_file)(r"\\?" + rf"\{src_file}")
output_dir = src_file.parent
if args.temp is not None:
    tmp_dir = Path(args.temp).resolve()
    if platform.system() == 'Windows':
        tmp_dir = type(tmp_dir)(r"\\?" + rf"\{tmp_dir}")
else:
    tmp_dir = output_dir / src_file.stem
cache_file = tmp_dir / f"{src_file.stem}.ffindex"
fast_output_file = tmp_dir / f"{src_file.stem}_fastpass.ivf"
tmp_final_output_file = tmp_dir / f"{src_file.stem}.ivf"
final_output_file = output_dir / f"{src_file.stem}.ivf"
xpsnr_log_file = tmp_dir / f"{src_file.stem}_xpsnr.log"
zones_file = tmp_dir / f"{src_file.stem}_zones.cfg"
stage_file = tmp_dir / f"{src_file.stem}_stage.txt"
stage_resume = 0
fast_speed = args.fast_speed
final_speed = args.final_speed
quality = args.quality
aggressive = args.aggressive
unshackle = args.unshackle
fast_params = args.fast_params if args.fast_params is not None else ""
final_params = args.final_params if args.final_params is not None else ""
auto_fgs = args.auto_fgs
verbose = args.verbose
resume = args.resume
no_boosting = args.no_boosting

if args.debug:
    print("=" * 54)
    print("SYSTEM INFORMATION")
    print("=" * 54)

    print(f"System: {platform.platform()}")

    # Get current username for censoring
    username = None
    for var in ['USERNAME', 'USER', 'LOGNAME']:
        username = os.getenv(var)
        if username:
            break

    def censor(text: str) -> str:
        return text.replace(username, '[USER]') if username else text

    print(f"Python Version: {sys.version}")
    print(f"Python Path: {censor(sys.executable)}")
    print(f"Current Directory: {censor(os.getcwd())}")

    print("=" * 54)
    print("SVT-AV1 VERSION INFORMATION")
    print("=" * 54)

    print(f"Binary: {censor(svt_bin)}")
    try:
        result = subprocess.run([svt_bin, "--version"], capture_output=True, text=True, timeout=5)
        version_text = (result.stdout or result.stderr).strip()
        if not version_text:
            result = subprocess.run([svt_bin], capture_output=True, text=True, timeout=5)
            version_text = (result.stdout or result.stderr).strip()
        for line in version_text.splitlines():
            print(line)
    except subprocess.TimeoutExpired:
        print("Command timed out")
    except FileNotFoundError:
        print("ERROR: SvtAv1EncApp not found. Make sure it's in your PATH or script directory")
    except PermissionError:
        print("ERROR: Permission denied when trying to execute SvtAv1EncApp")
    except Exception as e:
        print(f"An error occurred: {e}")

    print("=" * 54)
    print("SCRIPT INFORMATION")
    print("=" * 54)

    print(f"Auto-Boost-Essential {ver_str}")
    print(f"Vapoursynth Version: {vs.__version__[0]}.{vs.__version__[1]}")
    if hasattr(_vs, 'get_plugin_dir'):
        print(f"Plugin Directory: {censor(str(_vs.get_plugin_dir()))}")
    if hasattr(core, 'ffms2'):
        print("FFMS2 loaded")
    else:
        print("FFMS2 not present")
    if hasattr(core, 'vszip'):
        print(f"Vs-zip Version: {core.vszip.version[0]}.{core.vszip.version[1]}")
    else:
        print("Vs-zip not present")

    print(f'Source File: "{censor(str(src_file))}"')

    if fast_params:
        print(f'Fast Parameters: "{fast_params}"')
    if final_params:
        print(f'Final Parameters: "{final_params}"')

    print("=" * 54)
    print("=" * 54)
    raise SystemExit(1)

if not os.path.exists(src_file):
    print("The source input doesn't exist. Double-check the provided path.")
    raise SystemExit(1)

fast_tokens = fast_params.split()
if "--preset" in fast_tokens:
    index = fast_tokens.index("--preset")
    fast_speed = int(fast_tokens[index + 1])
elif fast_speed is not None and fast_speed not in ["medium", "fast", "faster"]:
    print("The fast pass speed must be either medium, fast or faster.")
    raise SystemExit(1)

final_tokens = final_params.split()
if "--preset" in final_tokens:
    index = final_tokens.index("--preset")
    final_speed = int(final_tokens[index + 1])
elif final_speed not in ["slower", "slow", "medium", "fast", "faster"]:
    print("The final pass speed must be either slower, slow, medium, fast or faster.")
    raise SystemExit(1)

if "--crf" in fast_tokens:
    try:
        quality = float(fast_tokens[fast_tokens.index("--crf") + 1])
    except (ValueError, IndexError):
        print("Invalid --crf value in --fast-params.")
        raise SystemExit(1)
elif "--crf" in final_tokens:
    try:
        quality = float(final_tokens[final_tokens.index("--crf") + 1])
    except (ValueError, IndexError):
        print("Invalid --crf value in --final-params.")
        raise SystemExit(1)
elif quality not in ["lower", "low", "medium", "high", "higher"]:
    print("The quality preset must be either lower, low, medium, high or higher.")
    raise SystemExit(1)

if stage != 0 and resume:
    print("Resume will auto-resume from the last (un)completed stage. You cannot provide both stage and resume.")
    raise SystemExit(1)

if no_boosting:
    stage = 4

if os.path.exists(tmp_dir):
    if resume and os.path.exists(stage_file): 
        with open(stage_file, "r") as file:
            lines = file.readlines()
            stage_resume = int(lines[0].strip())
            if stage_resume == 5:
                print('Final encode already finished. Nothing to resume.')
                raise SystemExit(0)
            else:
                print(f'Resuming from stage {stage_resume}.')

    if not resume and stage in [0, 1]:
        shutil.rmtree(tmp_dir)

if not os.path.exists(tmp_dir):
    os.makedirs(tmp_dir)

core.max_cache_size = 1024
console = Console()

def read_from_offset(file_path: Path, offset: int, size: int) -> bytes:
    with open(file_path, 'rb') as file:
        file.seek(offset)
        data = file.read(size)
    return data

def merge_ivf_parts(base_path: Path, output_path: Path, fwidth: int, fheight: int, ffpsnum: int, ffpsden: int) -> None:
    # Collect ivf parts
    base = base_path.stem.split("__")[0]
    base_escaped = glob.escape(base)
    parts = sorted(
        base_path.parent.glob(f"{base_escaped}__*.ivf"),
        key=lambda p: int(p.stem.split("__")[-1])
    )
    final_part = base_path.parent / f"{base}.ivf"
    if final_part.exists():
        parts.append(final_part)

    if not parts:
        print("No parts found to merge. Muxing aborted.")
        return

    num_frames = 0
    framedata = b''
    for i, part in enumerate(parts):

        if not os.path.exists(part):
            print(f"Part {i} not found. Muxing aborted.")
            return

        num_frames += int.from_bytes(read_from_offset(part, 24, 4), 'little')
        framedata += read_from_offset(part, 32, -1)

    with open(output_path, "wb+") as file:
        header = struct.pack(
            '<4sHH4sHHIII4s',
            b'DKIF',        # Signature                             0x00
            0,              # Version                               0x04
            32,             # Header size (don't change this)       0x06
            b'AV01',        # Codec FourCC                          0x08
            fwidth,         # Width                                 0x0C
            fheight,        # Height                                0x0E
            ffpsnum,        # Framerate numerator                   0x10
            ffpsden,        # Framerate denominator                 0x14
            num_frames,     # Number of frames (can be 0 initially) 0x18
            b'\0\0\0\0'     # Reserved                              0x1C
            # Follows array of frame headers
        )
        file.write(header)
        file.write(framedata)
        offset = 32 # Frame data start
        for i in range(num_frames): # Rewrite timestamps
            file.seek(offset)                                # Jump to header
            size = int.from_bytes(file.read(4), 'little')    # Get size of frame data
            file.write(i.to_bytes(8, "little"))              # Rewrite the timestamp
            offset += 12 + size                              # Size of frame + size of frame header

    if verbose:
        console.print(f"Merged {len(parts)} chunks into {output_path} ({num_frames} total frames)")

def create_offset_zones_file(original_zones_path: Path, offset_zones_path: Path, offset_frames: int) -> None:
    """
    Creates a new zones file with frame ranges offset by the specified number of frames.
    Removes zones that become invalid (end <= 0).

    :param original_zones_path: path to original zones file
    :type original_zones_path: Path
    :param offset_zones_path: path to new offset zones file
    :type offset_zones_path: Path
    :param offset_frames: number of frames to subtract from zone ranges
    :type offset_frames: int
    """
    if no_boosting:
        return

    if not original_zones_path.exists():
        print(f"Original zones file {original_zones_path} not found!")
        return

    with original_zones_path.open("r") as file:
        zones_content = file.read().strip()

    if not zones_content.startswith("Zones :"):
        print(f"Invalid zones file format in {original_zones_path}")
        return

    zones_data = zones_content.replace("Zones :", "").strip()
    zone_parts = [zone.strip() for zone in zones_data.split(";") if zone.strip()]

    offset_zones = []
    for zone in zone_parts:
        parts = zone.split(",")
        if len(parts) not in [3, 4]:
            continue

        start = int(parts[0])
        end = int(parts[1])
        crf = parts[2]

        new_start = start - offset_frames
        new_end = end - offset_frames

        # Skip invalid zones
        if new_end <= 0:
            continue

        # Clamp start to 0 if it goes negative (though this shouldn't happen with keyframe boundaries)
        if new_start < 0:
            new_start = 0

        offset_zones.append(f"{new_start},{new_end},{crf}")

    if offset_zones:
        with offset_zones_path.open("w") as file:
            file.write(f"Zones : {';'.join(offset_zones)};")

        if verbose:
            console.print(f"Offset: {offset_frames} frames")
            console.print(f"Zones: {len(zone_parts)} -> {len(offset_zones)}")
    else:
        print(f"No valid zones remaining after offset of {offset_frames} frames")

def read_ivf_frames(path: Path) -> tuple[bytes, list]:
    frames = []
    with open(path, "rb") as file:
        header = file.read(32) # IVF header
        while True:
            frame_header = file.read(12)
            if len(frame_header) < 12:
                break
            size, timestamp = struct.unpack("<IQ", frame_header)
            frame_data = file.read(size)
            if len(frame_data) < size:
                break
            frames.append((size, timestamp, frame_data))
    return header, frames

def trim_ivf_from_last_keyframe(ivf_path: Path, ivf_out_path: Path, last_gop_start_index: int) -> None:
    header, frames = read_ivf_frames(ivf_path)
    trimmed_frames = frames[:last_gop_start_index]
    if verbose:
        console.print(f"Encode frame count: {len(frames)}")
        console.print(f"Keeping {len(trimmed_frames)} frames (removing last GOP starting at frame {last_gop_start_index})")

    with open(ivf_out_path, "wb") as file:
        new_header = bytearray(header)
        new_header[24:28] = struct.pack("<I", len(trimmed_frames))
        file.write(new_header)

        for size, timestamp, frame_data in trimmed_frames:
            file.write(struct.pack("<IQ", size, timestamp))
            file.write(frame_data)

def get_next_filename(base_path: Path) -> Path:
    """
    Gets the next available ivf or zones filename for resumed encodes.

    :param base_path: path to base file
    :type base_path: Path

    :return: path to next available file
    :rtype: Path
    """
    base = base_path.stem
    suffix = base_path.suffix
    parent = base_path.parent

    base_escaped = glob.escape(base)
    files = sorted(parent.glob(f"{base_escaped}__*{suffix}"), key=lambda x: int(x.stem.split("__")[-1]))
    if not files:
        return parent / f"{base}__1{suffix}"

    last_index = int(files[-1].stem.split("__")[-1])
    return parent / f"{base}__{last_index + 1}{suffix}"

def get_total_previous_frames(enc_file: Path) -> int:
    """
    Sum the frame counts of all previously trimmed encode files like encode__1.ivf + encode__2.ivf...

    :param enc_file: path to encode
    :type enc_file: Path

    :return: frame number
    :rtype: int
    """
    base = enc_file.stem.split("__")[0]
    base_escaped = glob.escape(base)
    ivf_files = sorted(enc_file.parent.glob(f"{base_escaped}__*.ivf"), key=lambda x: int(x.stem.split('__')[-1]))

    total = 0
    for ivf in ivf_files:
        with open(ivf, "rb") as file:
            file.seek(24)
            frame_count = int.from_bytes(file.read(4), "little")
            total += frame_count
    return total

def parse_ivf_info(ivf_path: Path) -> tuple[list[int], bool, int, int, int, int, int]:
    """
    Parse an AV1 IVF bitstream for keyframe indices, resolution, frame count, and framerate.

    :param ivf_path: path to IVF file
    :type ivf_path: Path

    :return: keyframe indices, high resolution switch, frame count, width, height, fps num, fps den
    :rtype: tuple[list[int], bool, int, int, int, int, int]
    """
    if not ivf_path.exists():
        console.print("[red]Cannot find encoded IVF file. Did you run stage 1?")
        raise SystemExit(1)

    iframe_list: list[int] = []
    nframe = 0

    with open(ivf_path, "rb") as file:
        header = file.read(32)
        if len(header) < 32 or header[:4] != b"DKIF":
            console.print(f"[red]Invalid IVF file: {ivf_path}")
            raise SystemExit(1)

        fwidth, fheight, ffpsnum, ffpsden = struct.unpack("<HHII", header[12:24])

        while True:
            frame_header = file.read(12)
            if len(frame_header) < 12:
                break
            size, _ = struct.unpack("<IQ", frame_header)
            payload = file.read(size)
            if len(payload) < size:
                break

            pos = 0
            is_keyframe = False
            while pos < size:
                b0 = payload[pos]
                pos += 1
                obu_type = (b0 >> 3) & 0x0F
                obu_ext = (b0 >> 2) & 0x01
                obu_has_size = (b0 >> 1) & 0x01

                if obu_ext:
                    pos += 1

                if obu_has_size:
                    obu_size = 0
                    shift = 0
                    while pos < size:
                        byte = payload[pos]
                        pos += 1
                        obu_size |= (byte & 0x7F) << shift
                        if not (byte & 0x80):
                            break
                        shift += 7
                else:
                    obu_size = size - pos

                if obu_type in (3, 6) and obu_size > 0 and pos < size:
                    first_byte = payload[pos]
                    show_existing_frame = (first_byte >> 7) & 0x01
                    if show_existing_frame == 0:
                        frame_type = (first_byte >> 5) & 0x03
                        if frame_type == 0:
                            is_keyframe = True

                pos += obu_size

            if is_keyframe:
                iframe_list.append(nframe)
            nframe += 1

    hr = fwidth * fheight > 1920 * 1080
    if verbose:
        print("I-Frames:", iframe_list)
        console.print("Total I-Frames:", len(iframe_list))

    return iframe_list, hr, nframe, fwidth, fheight, ffpsnum, ffpsden

def set_resuming_params(enc_file: Path, zones_file: Path, state: str) -> tuple[int, Path, int, int, int, int]:
    """
    Determines where to resume encoding by trimming the current encode at the last full GOP,
    summing previous trimmed chunks, creating offset zones file, and returning the skip offset.

    :param enc_file: path to encode IVF
    :type enc_file: Path
    :param zones_file: path to original zones file
    :type zones_file: Path
    :param state: pass name ("fast" or "final")
    :type state: str

    :return: skip offset, offset zones file path, width, height, fps num, fps den
    :rtype: tuple[int, Path, int, int, int, int]
    """
    if not enc_file.exists():
        return 0, zones_file, 0, 0, 0, 0

    ranges, _, nframe_enc, fwidth, fheight, ffpsnum, ffpsden = parse_ivf_info(enc_file)
    try:
        nframe_src = len(core.ffms2.Source(source=str(src_file), cachefile=str(cache_file)))
    except Exception:
        console.print("[red]Cannot retrieve source frame count. Check your FFMS2 installation.")
        raise SystemExit(1)

    total_prev = get_total_previous_frames(enc_file)
    total_enc = total_prev + nframe_enc

    if verbose:
        console.print(f"Source: {nframe_src} frames\nEncode: {total_enc} frames")

    if total_enc > nframe_src:
        console.print(f"[red]Something wrong occurred with resume, report the issue and try re-running the {state} pass from scratch as a temporary workaround...")
        raise SystemExit(1)
    elif total_enc == nframe_src:
        print(f"Nothing to resume in the {state} pass. Continuing...")
        if state == "final":
            print('Stage 4 complete!')
            console.print("\n[bold]Auto-boost complete!")
            raise SystemExit(0)
        return 0, zones_file, 0, 0, 0, 0

    if len(ranges) <= 1:
        print(f"Not enough frames to resume in the {state} pass. Restarting...")
        os.remove(enc_file)
        return 0, zones_file, 0, 0, 0, 0

    last_gop_start = ranges[-1]
    resume_file = get_next_filename(enc_file)
    trim_ivf_from_last_keyframe(enc_file, resume_file, last_gop_start)

    total_resume_point = total_prev + last_gop_start
    print(f"Resuming the {state} pass from frame {total_resume_point}...")

    offset_zones_path = zones_file
    if state == "final" and zones_file.exists():
        offset_zones_path = get_next_filename(zones_file)
        create_offset_zones_file(zones_file, offset_zones_path, total_resume_point)

    return total_resume_point, offset_zones_path, fwidth, fheight, ffpsnum, ffpsden

def track_progress(resume_offset: int, svt_cmd: list[str], enc_pass: str) -> None:
    is_fast = " " if enc_pass == "fast" else ""

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        "[progress.percentage]{task.percentage:>3.0f}%",
        FPSColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console
    ) as progress:

        task = progress.add_task("[yellow]Initializing            ", total=None)
        svt_proc = None

        try:
            svt_proc = subprocess.Popen(
                svt_cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )

            buffer = ""
            recent_lines: list[str] = []
            total_frames: int | None = None
            encoding_desc = f"[green]Encoding {enc_pass} pass     {is_fast}"

            while True:
                chunk = os.read(svt_proc.stderr.fileno(), 256)
                if not chunk:
                    break
                buffer += chunk.decode("utf-8", errors="replace")
                parts = re.split(r"[\r\n]+", buffer)
                buffer = parts.pop()

                for line in parts:
                    line = re.sub(r"\x1b\[[0-9;]*m", "", line).strip()
                    if not line:
                        continue

                    if total_frames is None:
                        src_match = re.search(r"Initialized video source - \d+x\d+,\s*(\d+)\s*frames", line)
                        if src_match:
                            total_frames = int(src_match.group(1))
                            progress.update(task, description=encoding_desc, completed=resume_offset, total=total_frames)

                    enc_match = re.search(r"Encoding:\s+(\d+)/(\d+)\s+Frames", line)
                    if enc_match:
                        current = int(enc_match.group(1))
                        svt_total = int(enc_match.group(2))
                        if total_frames is None:
                            total_frames = resume_offset + svt_total
                            progress.update(task, description=encoding_desc, total=total_frames)
                        progress.update(task, completed=resume_offset + current)
                    else:
                        enc_no_total = re.search(r"Encoding:\s+(\d+)\s+Frames", line)
                        if enc_no_total:
                            if progress.tasks[task].description != encoding_desc:
                                progress.update(task, description=encoding_desc)
                            progress.update(task, completed=resume_offset + int(enc_no_total.group(1)))
                        elif not line.startswith("Encoding"):
                            recent_lines.append(line)
                            if len(recent_lines) > 20:
                                recent_lines.pop(0)

            svt_proc.wait()

            if svt_proc.returncode != 0:
                progress.stop()
                err_detail = "\n".join(recent_lines)
                console.print(f"[red]The {enc_pass} pass encountered an error:[/red] SVT-AV1 exited with code {svt_proc.returncode}")
                if err_detail:
                    console.print(err_detail)
                raise SystemExit(1)

            final_total = total_frames or (progress.tasks[task].completed or 0)
            done_kwargs = {"description": f"[cyan]Completed {enc_pass} pass    {is_fast}"}
            if progress.tasks[task].total != final_total:
                done_kwargs["total"] = final_total
            if progress.tasks[task].completed != final_total:
                done_kwargs["completed"] = final_total
            progress.update(task, **done_kwargs)

        except KeyboardInterrupt:
            progress.stop()
            console.print("\n[yellow]Interrupted by user (Ctrl+C). Stopping...[/yellow]")
            if svt_proc is not None:
                svt_proc.terminate()
                svt_proc.wait()
            raise SystemExit(1)
        except SystemExit:
            raise
        except Exception as e:
            progress.stop()
            console.print(f"[red]The {enc_pass} pass encountered an error:[/red]\n{e}")
            raise SystemExit(1)

def fast_pass() -> None:
    """
    Quick fast pass to gather scene complexity information.
    """
    encoder_params = ''
    if fast_speed is None:
        encoder_params += '--preset 10 '
    elif not isinstance(fast_speed, int):
        encoder_params += f'--speed {fast_speed} '
    if not isinstance(quality, (int, float)):
        encoder_params += f'--quality {quality} '
    if fast_params:
        encoder_params += f'{fast_params}'

    if verbose:
        console.print(f'Fast params: "{encoder_params.strip()}"')

    encoder_params_list = encoder_params.split()

    resume_offset = 0
    svt_resume_list: list[str] = []
    fwidth = fheight = ffpsnum = ffpsden = 0
    if resume:
        resume_offset, _, fwidth, fheight, ffpsnum, ffpsden = set_resuming_params(fast_output_file, zones_file, "fast")
        if resume_offset > 0:
            svt_resume_list = ['--skip', str(resume_offset)]

    fast_svt_cmd = [
        svt_bin,
        '-i', str(src_file),
        *svt_resume_list,
        '--progress', '2',
        *encoder_params_list,
        '-b', str(fast_output_file),
    ]

    track_progress(resume_offset, fast_svt_cmd, "fast")

    resume_file = tmp_dir / f"{fast_output_file.stem}__1.ivf"
    if resume and resume_file.exists():
        merge_ivf_parts(resume_file, fast_output_file, fwidth, fheight, ffpsnum, ffpsden)

def final_pass() -> None:
    """
    Final encoding pass with proper zone offsetting for resume functionality.
    """
    encoder_params = ''
    if not isinstance(final_speed, int):
        encoder_params += f'--speed {final_speed} '
    if not isinstance(quality, (int, float)):
        encoder_params += f'--quality {quality} '
    if auto_fgs:
        encoder_params += '--film-grain -1 --fgs-seed -1 '
    if final_params:
        encoder_params += f'{final_params}'

    if verbose:
        console.print(f'Final params: "{encoder_params.strip()}"')

    encoder_params_list = encoder_params.split()

    resume_offset = 0
    svt_resume_list: list[str] = []
    active_zones_path = zones_file
    fwidth = fheight = ffpsnum = ffpsden = 0
    if resume:
        resume_offset, active_zones_path, fwidth, fheight, ffpsnum, ffpsden = set_resuming_params(tmp_final_output_file, zones_file, "final")
        if resume_offset > 0:
            svt_resume_list = ['--skip', str(resume_offset)]

    final_svt_cmd = [
        svt_bin,
        '-i', str(src_file),
        *svt_resume_list,
        '--progress', '2',
        *encoder_params_list,
    ]

    if not no_boosting:
        final_svt_cmd.extend(['--config', str(active_zones_path)])

    final_svt_cmd.extend(['-b', str(tmp_final_output_file)])

    track_progress(resume_offset, final_svt_cmd, "final")

    resume_file = tmp_dir / f"{tmp_final_output_file.stem}__1.ivf"
    if resume and resume_file.exists():
        merge_ivf_parts(resume_file, tmp_final_output_file, fwidth, fheight, ffpsnum, ffpsden)

def calculate_metric() -> None:
    """
    Calculate XPSNR metrics score.
    """
    try:
        source_clip = core.ffms2.Source(source=str(src_file), cachefile=str(cache_file))
    except Exception:
        console.print("[red]Error indexing source file. Is it corrupted?")
        raise SystemExit(1)
    try:
        encoded_clip = core.ffms2.Source(source=str(fast_output_file), cache=False)
    except Exception:
        console.print("[red]Error indexing fast pass file. Did you run stage 1?")
        raise SystemExit(1)

    n_frames = len(source_clip)
    if n_frames != len(encoded_clip):
        console.print("[red]Source frame count and encode frame count are different. Did you successfully run stage 1?")
        raise SystemExit(1)

    if verbose:
        console.print(f"Source: {n_frames} frames\nEncode: {len(encoded_clip)} frames")

    try:
        result = core.vszip.XPSNR(source_clip, encoded_clip, temporal=False, verbose=False)
    except Exception:
        console.print("[red]vs-zip not found. Check your installation.")
        raise SystemExit(1)

    score_list = [[None] * n_frames for _ in range(3)]

    def get_xpsnrprops(n: int, f: vs.VideoFrame) -> None:
        for i, plane in enumerate(["Y", "U", "V"]):
            val = float(f.props.get(f"XPSNR_{plane}"))
            score_list[i][n] = 100.0 if isinf(val) else val

    with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            "[progress.percentage]{task.percentage:>3.0f}%",
            FPSColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console
        ) as progress:

        task = progress.add_task("[green]Calculating XPSNR scores", total=n_frames)

        def progress_func(n: int, num_frames: int) -> None:
            progress.update(task, completed=n)

        clip_async_render(
            result,
            outfile=None,
            progress=progress_func,
            callback=get_xpsnrprops
        )

        progress.update(task, description="[cyan]Calculated XPSNR scores ", completed=n_frames)

    del source_clip, encoded_clip
    gc.collect()

    with open(xpsnr_log_file, "w") as file:
        for index in range(n_frames):
            file.write(f"{index}: {score_list[0][index]} {score_list[1][index]} {score_list[2][index]}\n")

def calculate_zones(ranges: list[int], hr: bool, nframe: int) -> None:
    """
    Retrieves XPSNR scores, runs metrics aggregation and makes CRF adjustment decisions.

    :param ranges: scene changes list
    :type ranges: list[int]
    :param hr: switch for high resolution sources
    :type hr: bool
    :param nframe: source frame amount
    :type nframe: int
    """
    metric_scores: list[float] = []

    if not xpsnr_log_file.exists():
        console.print("[red]Cannot find the metrics file. Did you run the previous stages?")
        raise SystemExit(1)

    with open(xpsnr_log_file, "r") as file:
        for line in file:
            match = re.search(r"(\d+):\s+([0-9]+(?:\.[0-9]+)?)\s+([0-9]+(?:\.[0-9]+)?)\s+([0-9]+(?:\.[0-9]+)?)", line)
            if match:
                score_y = min(float(match.group(2)), 60.0)
                score_u = min(float(match.group(3)), 60.0)
                score_v = min(float(match.group(4)), 60.0)

                w_xpsnr_mse = (4.0 * 10.0 ** (-score_y / 10.0) + 10.0 ** (-score_u / 10.0) + 10.0 ** (-score_v / 10.0)) / 6.0
                score_weighted = -10.0 * log10(w_xpsnr_mse)
                metric_scores.append(score_weighted)
            else:
                console.print("[red]Unexpected error with metric log file.\nTry re-running stage 2. Exiting.")
                raise SystemExit(1)

    if len(metric_scores) < nframe:
        console.print("[red]Metric log has fewer frames than the encode. Try re-running stage 2. Exiting.")
        raise SystemExit(1)

    scene_scores: list[float] = []
    for index in range(len(ranges)):
        end_range = nframe if index == len(ranges) - 1 else ranges[index + 1]
        chunk_scores = metric_scores[ranges[index]:end_range]
        scene_scores.append(median(chunk_scores))

    global_ref = median(metric_scores[:nframe])

    if verbose:
        index_min = min(range(nframe), key=metric_scores.__getitem__)
        console.print(f'XPSNR:\n'
                      f'Median score: {global_ref:.4f}\n'
                      f'Worst scoring frame: {index_min} ({metric_scores[index_min]:.4f})')

    match quality:
        case "lower":
            crf = 45 if hr else 40
        case "low":
            crf = 40 if hr else 35
        case "medium":
            crf = 35 if hr else 30
        case "high":
            crf = 30 if hr else 25
        case "higher":
            crf = 25 if hr else 20
        case _:
            crf = quality

    limit = 10.0 if unshackle else (8.0 if aggressive else 5.0)
    multiplier = 5.0 if aggressive else 4.0

    with open(zones_file, "w") as file:
        for index in range(len(ranges)):
            end_range = nframe if index == len(ranges) - 1 else ranges[index + 1]
            scene_score = scene_scores[index]

            raw_adjustment = (global_ref - scene_score) * multiplier
            adjustment = max(-limit, min(limit, raw_adjustment))
            adjustment = round(adjustment * 4.0) / 4.0
            new_crf = max(1.0, min(70.0, crf - adjustment))

            if verbose:
                console.print(f'Chunk: [{ranges[index]}:{end_range}] / Score: {scene_score:.4f} / CRF adjustment: {-adjustment:+.2f} / Final CRF: {new_crf}')

            if index == 0:
                file.write(f"Zones : {ranges[index]},{end_range-1},{new_crf};")
            else:
                file.write(f"{ranges[index]},{end_range-1},{new_crf};")

    console.print("[cyan]Successfully computed zones.")

console.print("[bold]Auto-boost start!\n")

match stage:
    case 0:
        if stage_resume < 2:
            fast_pass()
            with open(stage_file, "w") as file:
                file.write("2")
            print('Stage 1 complete!')
        if stage_resume < 3:
            try:
                calculate_metric()
            except KeyboardInterrupt:
                console.print("\n[yellow]Interrupted by user (Ctrl+C). Stopping...[/yellow]")
                raise SystemExit(1)
            with open(stage_file, "w") as file:
                file.write("3")
            print('Stage 2 complete!')
        if stage_resume < 4:
            try:
                ranges, hr, nframe, _, _, _, _ = parse_ivf_info(fast_output_file)
                calculate_zones(ranges, hr, nframe)
            except KeyboardInterrupt:
                console.print("\n[yellow]Interrupted by user (Ctrl+C). Stopping...[/yellow]")
                raise SystemExit(1)
            with open(stage_file, "w") as file:
                file.write("4")
            print('Stage 3 complete!')
        if stage_resume < 5:
            final_pass()
            shutil.move(tmp_final_output_file, final_output_file)
            with open(stage_file, "w") as file:
                file.write("5")
            print('Stage 4 complete!')
    case 1:
        fast_pass()
        with open(stage_file, "w") as file:
            file.write("2")
        print('Stage 1 complete!')
    case 2:
        try:
            calculate_metric()
        except KeyboardInterrupt:
            console.print("\n[yellow]Interrupted by user (Ctrl+C). Stopping...[/yellow]")
            raise SystemExit(1)
        with open(stage_file, "w") as file:
            file.write("3")
        print('Stage 2 complete!')
    case 3:
        try:
            ranges, hr, nframe, _, _, _, _ = parse_ivf_info(fast_output_file)
            calculate_zones(ranges, hr, nframe)
        except KeyboardInterrupt:
            console.print("\n[yellow]Interrupted by user (Ctrl+C). Stopping...[/yellow]")
            raise SystemExit(1)
        with open(stage_file, "w") as file:
            file.write("4")
        print('Stage 3 complete!')
    case 4:
        final_pass()
        shutil.move(tmp_final_output_file, final_output_file)
        with open(stage_file, "w") as file:
            file.write("5")
        if not no_boosting:
            print('Stage 4 complete!')
    case _:
        console.print("[red]Stage argument invalid, exiting.")
        raise SystemExit(1)

console.print("\n[bold]Auto-boost complete!")