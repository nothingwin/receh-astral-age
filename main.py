"""Entry for make.fun 'Astral Age Sprint: One Minute of Star Magic'.

The video itself (video.mp4, made by make_video.py in this repo) is a
60-second vertical pilot for an 80s New Age space-magic fantasy
series: a hooded traveller lights the eight sigils of the Astral Age
and opens the great chrome gate. The judge sees a sheet of 8 stills,
so this program copies keyframes.jpg — the sheet made from video.mp4
with the exact commands in the kit's RULES.txt — to /output/entry.png
and prints that path. The sheet is 1004 by 886 pixels and about
143 KB, inside the gate's caps of 1024 by 1024 and 1 MiB.
"""

import os
import shutil


def main():
    out = os.path.join(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"),
                       "entry.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "keyframes.jpg")
    shutil.copyfile(src, out)
    print(out)


if __name__ == "__main__":
    main()
