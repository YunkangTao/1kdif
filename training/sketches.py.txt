"""Hand-drawn layouts for initialization only. The sampler never imports this file.

Each operation contains a material ID, type and hex xy coordinates. An asterisk mirrors it.
E ellipse, B rectangle, P polygon, L polyline, F thin line, D and S large and small dots.
"""

import numpy as np

DESIGN = [
    # plane
    "1P 78 12 32 b6|3P 78 22 a6|0E 64 74|4D 64|2P 19 14 34 57|6P 15 24 46 36|1P 08 38 b5 e5 f6 d7 5a 39|4P 18 48 b5 e5 f6 d6 59|2L 39 d6|0L c6 d6|0S 77|0S 96|1P b7 7d 5e 68|3P 78 a7 6d|6L 5e 7d|1E 89 aa|4L 89 a8|0D a9|3F 26 58",
    # car
    "0E 1b ec|2P 18 35 75 a5 c7 e8 f9 eb 1b|3P 18 35 a5 d8|5P 28 45 a5 c7|0P 37 55 75 77|0P 87 85 a5 c7|5P 87 85 a6 b7|4F 95 b7|2L 75 77|3F 28 d8|7L 29 e9|4B d9 e9|0B da fa|6D 19|1F 5a aa|0E* 2a 4c|3D* 3b|0S* 3b|1F 78 7a|4S 89",
    # bird
    "1L 0e fc|3F 0d bd|1L 7a 7c 6d|0L 9a 9d ad|1P 57 0c 4b 89|3L 1b 59|2E 46 bb|3E 69 bb|6E 87 b9|2E 83 c7|1P 74 93 c3 c6 86|4P 95 b6 a7|6P c5 f6 c6|1F c6 e6|4D b5|0D b5|4S b5|1P 77 a8 6a 2a|7E 57 89|4F 58 89|3L 49 69",
    # cat
    "2E 2a df|3E 5b af|1P* 17 11 73 68|2P* 17 21 73 68|6P* 35 22 55|2E 14 ed|3E 49 bc|3P 74 98 69|1P* 54 56 44|1P* 24 46 35|1L* 38 18|1L* 39 29|1E* 46 67|3E* 46 57|0D* 57|4S* 56|4E* 59 7a|0P 69 99 7a|6L 69 89|1F* 7a 6b|4F* 59 19|4F* 5a 0b",
    # deer
    "1L c5 a3 a1|1L c4 d3 e1|1L b3 c1|1F d3 d1|1F b3 92|2P b6 93 b4|2P c5 d3 e3|1L 59 6b 6e|1L 99 9d|2P 38 58 4b 3e|1L 4b 3e|0S 3e|1L a9 bb be|2E 38 aa|3P 3a a9 99 69|4D 38|2P 89 a5 c4 e6 c7 b6 aa|3P 99 b6 b8|4S 59|4S 78|0S c5|0D e6|3L b6 c7",
    # dog
    "2E 2b df|4E 5b af|2E 13 ec|1P* 13 52 47 3b 1a|1E* 13 4a|7E* 24 3a|3F* 34 28|3P* 73 55 79|7E* 45 77|3L* 45 65|0E* 56 67|4S* 56|3E 58 ab|1E 6a 9c|6E 7b 8d|1F 8b 8c|4E* 59 7b|0E 69 99|4S 79|0L* 6b 7a",
    # frog
    "0E 2b dc|1E* 19 4c|2E* 18 4b|1L* 2b 4a|3E 39 cc|2E* 34 66|2E 25 d9|3E* 45 55|1D* 55|0S* 55|4S* 45|7P 38 69 99 c8 8a 5a|0F* 38 69|3L 69 99|1S* 67|2L* 58 5c 3d|3F* 58 5b|3D* 4d|2F* 4d 2e|2F* 4d 5e|1S* 29|1S* 38|1S* 49",
    # horse
    "0P 56 26 1c 3a|1L 36 18 1b|1L 49 6b 5e|1L a9 8b 9e|2P 37 58 49 3c 2e|1L 3b 2e|2P 99 b8 be|1L a9 bb be|0D 2e|0D be|3F aa be|2E 36 ba|7E 38 59|1P 39 a9 8a|3F 46 86|0P 76 91 b2 c7|2P 89 94 b1 c3 e5 d6 b5 a9|2P a3 91 b2|0S c4|0D e6|4L c3 d5|1L b5 a8",
    # ship
    "1P 09 f9 ca 9c 4c|2P 1a ca 9c 4c|3L 19 e9|4B 47 b8|4B 75 b7|5L 87 b7|0L 83 86|4L 63 a3|5F 83 58|5F 83 d9|6B 55 66|0L 55 65|4B 36 47|5L 47 67|0F 59 d9|4F 39 e9|4L 1c 5d ad ed|5L 3d 8d|4F 0d 2d|3F 4e ce|4F b9 e9",
    # truck
    "0B 1a eb|4B 13 9a|3B 18 9a|5L 13 93|5B 19 9a|1F 24 28|1F 84 88|2B 34 76|3F 35 75|2P a4 c4 e8 fa eb ab|5P a5 c5 d8 a8|0B b6 c7|3L a8 e8|1L a4 a9|0E* 2a 4c|4D* 3b|0S* 3b|0E 5a 7c|4D 6b|4D ea|0B ea fa|4F e9 f9|1L 9a ba",
]


def parse(s):
    parts = []
    for t in s.split("|"):
        m, *pts = t.split()
        c = int(m[0])
        op = {
            "E": 0,
            "B": 1,
            "P": len(pts) - 1,
            "L": len(pts) + 8,
            "D": 13,
            "F": 14,
            "S": 15,
        }[m[1]]
        parts.append(
            (
                c * 32 + op + 16 * ("*" in m),
                np.array([[int(x, 16), int(y, 16)] for x, y in pts]),
            )
        )
    return parts
