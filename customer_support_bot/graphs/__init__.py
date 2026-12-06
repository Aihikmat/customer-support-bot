"""The four graphs from the tutorial, keyed by part number."""

from .multi_agent import build_part_4
from .single_agent import build_part_1, build_part_2, build_part_3

BUILDERS = {1: build_part_1, 2: build_part_2, 3: build_part_3, 4: build_part_4}
