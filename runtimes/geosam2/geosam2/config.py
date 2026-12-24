"""The sizes of the published network. Tests use a smaller one."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    image_size: int = 1024
    # The Hiera encoder: channels and heads of its first stage, then for every
    # stage its blocks and window size. A listed block attends to the whole image.
    width: int = 112
    heads: int = 2
    stages: tuple = (2, 3, 16, 3)
    windows: tuple = (8, 4, 14, 7)
    global_blocks: tuple = (12, 16, 20)

    def blocks(self):
        """(input channels, output channels, heads, window or 0) of every block.

        The first block of a stage doubles the channels, halves the image, and
        still uses the window of the stage before it.
        """
        width, heads, window, found = self.width, self.heads, self.windows[0], []
        for stage, count in enumerate(self.stages):
            for block in range(count):
                grows = stage > 0 and block == 0
                output = 2 * width if grows else width
                heads *= 2 if grows else 1
                size = 0 if len(found) in self.global_blocks else window
                found.append((width, output, heads, size))
                width, window = output, self.windows[stage]
        return found

    def stage_ends(self):
        return [sum(self.stages[:stage + 1]) - 1 for stage in range(len(self.stages))]


# Channels of the image features and of a remembered view.
FEATURES = 256
MEMORY = 64
# Remembered views that are told apart by how long ago they were seen. The last
# slot is for the view that the part was selected in.
MEMORY_SLOTS = 7
# The score of every pixel of a view that does not show the part.
ABSENT = -1024.0
