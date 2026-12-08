import json
import subprocess
import sys

from traffic_vision.video.probe import tool_versions


def video_diagnostics() -> dict:
    tools = tool_versions()
    result = {"tools": tools, "libraries": None, "ready": False}
    try:
        check = subprocess.run(
            [
                sys.executable,
                "-c",
                "import av,cv2,numpy,json; "
                "print(json.dumps({'pyav': av.__version__, 'opencv': cv2.__version__, "
                "'numpy': numpy.__version__, 'h264_decoder': av.codec.Codec('h264','r').name, "
                "'h264_encoder': av.codec.Codec('libx264','w').name, "
                "'ffmpeg_libraries': av.library_versions}))",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=90,
        )
        result["libraries"] = json.loads(check.stdout)
        result["ready"] = all(tool["version"] is not None for tool in tools.values())
    except (OSError, subprocess.SubprocessError, ValueError):
        result["error"] = (
            "Video dependencies unavailable; install the vision extra and FFmpeg tools"
        )
    return result
