#!/usr/bin/env python3
"""
Hardened AXCL FFmpeg wrapper for Frigate 0.18.4 (/opt/axcl-ffmpeg/bin/ffmpeg).

What it does:
1. Isolates /usr/lib/axcl/ffmpeg in LD_LIBRARY_PATH so Frigate's system/OpenCV
   libraries are untouched.
2. Transparently delegates VAAPI / libx264 / libx265 invocations to Frigate's
   bundled FFmpeg 7.0 (/usr/lib/ffmpeg/7.0/bin/ffmpeg) when present, so mixed
   AX-M1 + VAAPI or preview/birdseye configs never break even if ffmpeg.path is
   configured globally.
3. When invoked with h264_axdec or hevc_axdec on a single rtsp:// input (detect
   pipeline), transparently pre-demuxes RTSP with:
     -c:v copy -bsf:v dump_extra=freq=keyframe -f h264|hevc pipe:1
   into h264_axdec/hevc_axdec reading pipe:0. This guarantees AX650N VDEC always
   receives [SPS][PPS][IDR] on its first packet, eliminating mid-GOP
   AX_ERR_VDEC_STRM_ERROR -> libavcodec/decode.c:471 SIGABRT crashes.
4. Protects Frigate's rawvideo stdout stream from AXCL spdlog stdout pollution:
   libaxcl_rt.so prints "[E][context][axclrtGetCurrentContext][83]: thread N
   hasn't binded any context yet" directly to fd 1 (stdout), which otherwise
   inserts ~112 garbage bytes before frame 0 and shifts every rawvideo frame!
   When output targets pipe:/pipe:1/-, the wrapper dups fd 1 to an extra fd
   (e.g. pipe:3) for FFmpeg rawvideo output and captures decoder fd 1 into the
   filtered stderr stream -- zero copies, bit-exact rawvideo frames.
5. Guarantees zero orphan/zombie feeder or decoder processes via:
   - Linux PR_SET_PDEATHSIG(SIGKILL) on both child processes
   - Clean SIGTERM/SIGINT/SIGHUP propagation with 2s grace -> SIGKILL fallback
   - Immediate teardown when Frigate closes stdout (SIGPIPE) or feeder fails
6. Filters only the benign AXCL init message ("axclrtGetCurrentContext ...
   hasn't binded any context yet") and shutdown-time feeder Broken pipe noise,
   forwarding all real stderr/axcl messages unbuffered.
"""

import ctypes
import os
import signal
import subprocess
import sys
import threading

REAL_AXCL_FFMPEG = "/usr/bin/axcl/ffmpeg/ffmpeg"
SYSTEM_FFMPEG = "/usr/lib/ffmpeg/7.0/bin/ffmpeg"
PR_SET_PDEATHSIG = 1

_HARMLESS_AXCL_MARKER_A = b"[axclrtGetCurrentContext]"
_HARMLESS_AXCL_MARKER_B = b"hasn't binded any context yet"
_FEEDER_SHUTDOWN_NOISE = (
    b"Broken pipe",
    b"Error muxing a packet",
    b"Error writing trailer",
    b"Error closing file",
    b"Task finished with error code: -32",
    b"Last message repeated",
)


def _set_pdeathsig_sigkill() -> None:
    """Ensure kernel kills child immediately if wrapper dies unexpectedly (e.g. SIGKILL)."""
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL)
    except Exception:
        pass


def _make_axcl_env() -> dict[str, str]:
    env = os.environ.copy()
    ld = env.get("LD_LIBRARY_PATH", "")
    ax_ld = "/usr/lib/axcl/ffmpeg:/usr/lib/axcl"
    env["LD_LIBRARY_PATH"] = f"{ax_ld}:{ld}" if ld else ax_ld
    return env


def _needs_system_ffmpeg(args: list[str]) -> bool:
    """Detect VAAPI or libx264/libx265 calls unsupported by AXCL's FFmpeg build."""
    if not os.path.exists(SYSTEM_FFMPEG):
        return False
    for i, a in enumerate(args):
        if a in ("vaapi", "libx264", "libx265"):
            return True
        if "scale_vaapi" in a or "vaapi=gpu" in a:
            return True
        if a == "-hwaccel" and i + 1 < len(args) and args[i + 1] == "vaapi":
            return True
    return False


def _find_axdec_rtsp(args: list[str]) -> tuple[str | None, int | None]:
    """Return (codec, index_of_-i) if single-RTSP axdec decode without audio encode."""
    codec = None
    rtsp_indices: list[int] = []
    total_inputs = 0
    for i, a in enumerate(args):
        if a in ("h264_axdec", "hevc_axdec"):
            codec = a
        elif a == "-i" and i + 1 < len(args):
            total_inputs += 1
            if args[i + 1].startswith("rtsp://"):
                rtsp_indices.append(i)
        elif a in ("-c:a", "-acodec") and i + 1 < len(args) and args[i + 1] != "none":
            return None, None

    if codec and total_inputs == 1 and len(rtsp_indices) == 1:
        return codec, rtsp_indices[0]
    return None, None


def _forward_log_stream(
    pipe,
    is_feeder: bool,
    terminating: threading.Event,
    decoder_done: threading.Event,
) -> None:
    """Forward stderr (or isolated AXCL stdout) line-by-line unbuffered, filtering benign noise."""
    err_buf = sys.stderr.buffer
    try:
        while True:
            line = pipe.readline()
            if not line:
                break
            if _HARMLESS_AXCL_MARKER_A in line and _HARMLESS_AXCL_MARKER_B in line:
                continue
            if is_feeder and (terminating.is_set() or decoder_done.is_set()):
                if any(tok in line for tok in _FEEDER_SHUTDOWN_NOISE):
                    continue
            try:
                err_buf.write(line)
                err_buf.flush()
            except BrokenPipeError:
                break
    except Exception:
        pass
    finally:
        try:
            pipe.close()
        except Exception:
            pass


def _stop_proc(proc: subprocess.Popen, grace_s: float = 2.0) -> int:
    """Terminate a child cleanly with SIGTERM, escalating to SIGKILL after grace_s."""
    if proc.poll() is None:
        try:
            proc.terminate()
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass
    return proc.returncode if proc.returncode is not None else -1


def _build_pipeline_cmds(
    args: list[str],
    codec: str,
    rtsp_idx: int,
    video_fd: int | None,
) -> tuple[list[str], list[str]]:
    """Build (feeder_cmd, decoder_cmd) for RTSP Annex-B H.264/HEVC decoding."""
    fmt = "h264" if codec == "h264_axdec" else "hevc"
    rtsp_url = args[rtsp_idx + 1]
    pre_args = args[:rtsp_idx]
    post_args = list(args[rtsp_idx + 2 :])

    feeder_input_opts: list[str] = []
    dec_pre_args: list[str] = []
    h264_level: str | None = None
    hevc_level: str | None = None
    rtsp_val_flags = {
        "-rtsp_transport",
        "-timeout",
        "-stimeout",
        "-rw_timeout",
        "-user_agent",
        "-analyzeduration",
        "-probesize",
        "-fflags",
        "-flags",
        "-max_delay",
        "-reorder_queue_size",
        "-rtbufsize",
        "-allowed_media_types",
    }
    has_wallclock = False
    i = 0
    while i < len(pre_args):
        a = pre_args[i]
        if a == "-ax_h264_level" and i + 1 < len(pre_args):
            h264_level = pre_args[i + 1]
            i += 2
        elif a == "-ax_hevc_level" and i + 1 < len(pre_args):
            hevc_level = pre_args[i + 1]
            i += 2
        elif a in rtsp_val_flags and i + 1 < len(pre_args):
            feeder_input_opts.extend([a, pre_args[i + 1]])
            i += 2
        elif a == "-use_wallclock_as_timestamps" and i + 1 < len(pre_args):
            has_wallclock = True
            dec_pre_args.extend([a, pre_args[i + 1]])
            i += 2
        elif a == "-avoid_negative_ts" and i + 1 < len(pre_args):
            dec_pre_args.extend([a, pre_args[i + 1]])
            i += 2
        else:
            dec_pre_args.append(a)
            i += 1

    if not has_wallclock:
        # Raw Annex-B pipe carries no container timestamps; wallclock PTS keeps
        # Frigate's -vf fps=N pacing accurate for all camera framerates.
        dec_pre_args.extend(["-use_wallclock_as_timestamps", "1"])

    if video_fd is not None:
        for idx in range(len(post_args) - 1, -1, -1):
            if post_args[idx] in ("pipe:", "pipe:1", "-"):
                post_args[idx] = f"pipe:{video_fd}"
                break

    feeder_bsf = "dump_extra=freq=keyframe"
    if h264_level and fmt == "h264":
        feeder_bsf = f"h264_metadata=level={h264_level},dump_extra=freq=keyframe"
    elif hevc_level and fmt == "hevc":
        feeder_bsf = f"hevc_metadata=level={hevc_level},dump_extra=freq=keyframe"

    feeder_cmd = [
        REAL_AXCL_FFMPEG,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        *feeder_input_opts,
        "-i",
        rtsp_url,
        "-an",
        "-sn",
        "-dn",
        "-c:v",
        "copy",
        "-bsf:v",
        feeder_bsf,
        "-f",
        fmt,
        "pipe:1",
    ]
    dec_cmd = [
        REAL_AXCL_FFMPEG,
        "-nostdin",
        *dec_pre_args,
        "-f",
        fmt,
        "-i",
        "pipe:0",
        *post_args,
    ]
    return feeder_cmd, dec_cmd


def main() -> int:
    args = sys.argv[1:]

    if _needs_system_ffmpeg(args):
        os.execv(SYSTEM_FFMPEG, [SYSTEM_FFMPEG] + args)

    ax_env = _make_axcl_env()
    codec, rtsp_idx = _find_axdec_rtsp(args)
    if not codec or rtsp_idx is None:
        os.execve(REAL_AXCL_FFMPEG, [REAL_AXCL_FFMPEG] + args, ax_env)

    # Isolate stdout rawvideo pipe from libaxcl_rt.so console logs written to fd 1.
    video_fd: int | None = None
    post_slice = args[rtsp_idx + 2 :]
    if any(tok in ("pipe:", "pipe:1", "-") for tok in post_slice):
        video_fd = os.dup(1)
        os.set_inheritable(video_fd, True)

    feeder_cmd, dec_cmd = _build_pipeline_cmds(args, codec, rtsp_idx, video_fd)

    terminating = threading.Event()
    decoder_done = threading.Event()
    received_sig: list[int] = []

    feeder = subprocess.Popen(
        feeder_cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=ax_env,
        preexec_fn=_set_pdeathsig_sigkill,
    )
    try:
        dec_stdout = subprocess.PIPE if video_fd is not None else sys.stdout
        pass_fds = (video_fd,) if video_fd is not None else ()
        decoder = subprocess.Popen(
            dec_cmd,
            stdin=feeder.stdout,
            stdout=dec_stdout,
            stderr=subprocess.PIPE,
            env=ax_env,
            pass_fds=pass_fds,
            preexec_fn=_set_pdeathsig_sigkill,
        )
    except Exception:
        if video_fd is not None:
            os.close(video_fd)
        _stop_proc(feeder, grace_s=1.0)
        raise
    finally:
        if feeder.stdout is not None:
            feeder.stdout.close()
        if video_fd is not None:
            try:
                os.close(video_fd)
            except OSError:
                pass

    threads: list[threading.Thread] = [
        threading.Thread(
            target=_forward_log_stream,
            args=(feeder.stderr, True, terminating, decoder_done),
            daemon=True,
        ),
        threading.Thread(
            target=_forward_log_stream,
            args=(decoder.stderr, False, terminating, decoder_done),
            daemon=True,
        ),
    ]
    if video_fd is not None and decoder.stdout is not None:
        threads.append(
            threading.Thread(
                target=_forward_log_stream,
                args=(decoder.stdout, False, terminating, decoder_done),
                daemon=True,
            )
        )
    for t in threads:
        t.start()

    def _on_signal(signum: int, _frame) -> None:
        if not received_sig:
            received_sig.append(signum)
        terminating.set()
        for proc in (decoder, feeder):
            if proc.poll() is None:
                try:
                    proc.send_signal(signum)
                except ProcessLookupError:
                    pass

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, _on_signal)

    feeder_failed_early: int | None = None
    try:
        while True:
            try:
                dec_rc = decoder.wait(timeout=0.5)
                break
            except subprocess.TimeoutExpired:
                f_poll = feeder.poll()
                if f_poll is not None and f_poll != 0 and feeder_failed_early is None:
                    feeder_failed_early = f_poll
                if terminating.is_set():
                    dec_rc = _stop_proc(decoder, grace_s=2.0)
                    break
    finally:
        decoder_done.set()
        if decoder.poll() is None:
            dec_rc = _stop_proc(decoder, grace_s=2.0)
        if feeder_failed_early is None:
            f_poll = feeder.poll()
            if f_poll is not None and f_poll != 0 and dec_rc != 0:
                feeder_failed_early = f_poll
        _stop_proc(feeder, grace_s=2.0)
        for t in threads:
            t.join(timeout=1.0)

    if received_sig:
        return 128 + received_sig[0]
    if dec_rc == 0 and feeder_failed_early is not None:
        return feeder_failed_early if feeder_failed_early > 0 else 1
    if dec_rc < 0:
        return 128 + (-dec_rc)
    return dec_rc


if __name__ == "__main__":
    sys.exit(main())
