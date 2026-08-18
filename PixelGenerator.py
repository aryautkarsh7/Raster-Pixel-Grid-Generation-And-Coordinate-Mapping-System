import argparse
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# --------------------------------------------------------------------------
# COLOR CONSTANTS (R, G, B) in 0-255
# --------------------------------------------------------------------------
BLACK   = (0, 0, 0)
WHITE   = (255, 255, 255)
RED     = (231, 76, 60)
GREEN   = (46, 204, 113)
BLUE    = (52, 152, 219)
YELLOW  = (241, 196, 15)
MAGENTA = (155, 89, 182)
CYAN    = (26, 188, 156)
GREY    = (52, 60, 70)


# ==========================================================================
#  1. FRAME BUFFER  --  the raster pixel grid
# ==========================================================================
class RasterGrid:
    """
    A software frame buffer.

    Internally the buffer is a numpy array of shape (height, width, 3).
    Memory is stored row-major, top row first (exactly how video RAM works),
    but the PUBLIC api uses the mathematical convention:

            y
            ^
            |
        (0,0) -----> x        origin at BOTTOM-LEFT

    so  buffer_row = height - 1 - y   is the only place the flip happens.
    """

    def __init__(self, width, height, bg=BLACK):
        self.width = int(width)
        self.height = int(height)
        self.bg = bg
        self.buffer = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        self.pixel_writes = 0          # counter, used to report raster ops
        self.clip = None               # optional scissor rect (xmin,xmax,ymin,ymax)
        self.clipped_out = 0           # pixels rejected by the clip test
        self.clear()

    # ---------------- viewport clipping (scissoring) ----------------
    def set_clip(self, xmin, xmax, ymin, ymax):
        """Restrict all further drawing to this rectangle (pixel-level clipping)."""
        self.clip = (xmin, xmax, ymin, ymax)
        self.clipped_out = 0

    def clear_clip(self):
        self.clip = None

    # ---------------- basic buffer operations ----------------
    def clear(self, color=None):
        """Reset every pixel of the frame buffer to the background colour."""
        color = self.bg if color is None else color
        self.buffer[:, :] = color
        self.pixel_writes = 0

    def in_bounds(self, x, y):
        return 0 <= x < self.width and 0 <= y < self.height

    def set_pixel(self, x, y, color=WHITE):
        """
        set_pixel(x, y) -- the fundamental raster operation.
        Every algorithm below finally calls only this function.
        Pixels outside the grid are silently clipped.
        """
        x, y = int(round(x)), int(round(y))
        if not self.in_bounds(x, y):
            return False
        if self.clip:                                  # scissor test
            xmin, xmax, ymin, ymax = self.clip
            if not (xmin <= x <= xmax and ymin <= y <= ymax):
                self.clipped_out += 1
                return False
        self.buffer[self.height - 1 - y, x] = color   # y-flip -> memory row
        self.pixel_writes += 1
        return True

    def get_pixel(self, x, y):
        """Read back the colour of a pixel (used by fill algorithms)."""
        x, y = int(round(x)), int(round(y))
        if not self.in_bounds(x, y):
            return None
        return tuple(int(c) for c in self.buffer[self.height - 1 - y, x])

    def memory_report(self):
        """Frame buffer size calculation -- standard viva question."""
        bits_per_pixel = 24
        total_bits = self.width * self.height * bits_per_pixel
        return {
            "resolution": f"{self.width} x {self.height}",
            "total_pixels": self.width * self.height,
            "bits_per_pixel": bits_per_pixel,
            "buffer_size_bytes": total_bits // 8,
            "buffer_size_KB": round(total_bits / 8 / 1024, 2),
            "aspect_ratio": round(self.width / self.height, 3),
        }

    # ---------------- scan conversion : LINES ----------------
    def draw_line_dda(self, x1, y1, x2, y2, color=WHITE):
        """
        DDA (Digital Differential Analyzer).
        Uses floating point accumulation -> simple but slower / round-off error.
        """
        x1, y1, x2, y2 = float(x1), float(y1), float(x2), float(y2)
        dx, dy = x2 - x1, y2 - y1
        steps = int(max(abs(dx), abs(dy)))
        if steps == 0:
            self.set_pixel(x1, y1, color)
            return [(int(x1), int(y1))]
        x_inc, y_inc = dx / steps, dy / steps
        pts, x, y = [], x1, y1
        for _ in range(steps + 1):
            self.set_pixel(x, y, color)
            pts.append((int(round(x)), int(round(y))))
            x += x_inc
            y += y_inc
        return pts

    def draw_line_bresenham(self, x1, y1, x2, y2, color=WHITE):
        """
        Bresenham's line algorithm (integer only, uses decision parameter).
        Generalised for all 8 octants.
        """
        x1, y1, x2, y2 = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))
        dx, dy = abs(x2 - x1), abs(y2 - y1)
        sx = 1 if x1 < x2 else -1
        sy = 1 if y1 < y2 else -1
        pts = []
        if dx >= dy:                       # gentle slope, step along x
            p = 2 * dy - dx                # initial decision parameter
            for _ in range(dx + 1):
                self.set_pixel(x1, y1, color)
                pts.append((x1, y1))
                if p >= 0:
                    y1 += sy
                    p -= 2 * dx
                p += 2 * dy
                x1 += sx
        else:                              # steep slope, step along y
            p = 2 * dx - dy
            for _ in range(dy + 1):
                self.set_pixel(x1, y1, color)
                pts.append((x1, y1))
                if p >= 0:
                    x1 += sx
                    p -= 2 * dy
                p += 2 * dx
                y1 += sy
        return pts

    # ---------------- scan conversion : CIRCLE ----------------
    def draw_circle_midpoint(self, xc, yc, r, color=WHITE):
        """Midpoint circle algorithm using 8-way symmetry."""
        xc, yc, r = int(xc), int(yc), int(r)
        x, y = 0, r
        p = 1 - r
        while x <= y:
            self._plot_octants(xc, yc, x, y, color)
            x += 1
            if p < 0:
                p += 2 * x + 1
            else:
                y -= 1
                p += 2 * (x - y) + 1

    def _plot_octants(self, xc, yc, x, y, color):
        for dx, dy in ((x, y), (-x, y), (x, -y), (-x, -y),
                       (y, x), (-y, x), (y, -x), (-y, -x)):
            self.set_pixel(xc + dx, yc + dy, color)

    # ---------------- polygon ----------------
    def draw_polygon(self, verts, color=WHITE):
        n = len(verts)
        for i in range(n):
            x1, y1 = verts[i]
            x2, y2 = verts[(i + 1) % n]
            self.draw_line_bresenham(x1, y1, x2, y2, color)

    def fill_polygon_scanline(self, verts, color=WHITE):
        """
        Scanline polygon fill:
        for every scanline y, find x-intersections with all edges,
        sort them, and fill between alternate pairs (odd-even rule).
        """
        ys = [v[1] for v in verts]
        y_min, y_max = int(np.floor(min(ys))), int(np.ceil(max(ys)))
        n = len(verts)
        for y in range(y_min, y_max + 1):
            xs = []
            for i in range(n):
                x1, y1 = verts[i]
                x2, y2 = verts[(i + 1) % n]
                if y1 == y2:                       # horizontal edge -> skip
                    continue
                if min(y1, y2) <= y < max(y1, y2):  # edge crosses this scanline
                    x = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
                    xs.append(x)
            xs.sort()
            for i in range(0, len(xs) - 1, 2):     # fill span pairs
                for x in range(int(np.ceil(xs[i])), int(np.floor(xs[i + 1])) + 1):
                    self.set_pixel(x, y, color)

    # ---------------- boundary fill ----------------
    def boundary_fill(self, x, y, fill_color, boundary_color):
        """Iterative 4-connected boundary fill (stack based, no recursion limit)."""
        stack = [(int(x), int(y))]
        while stack:
            px, py = stack.pop()
            c = self.get_pixel(px, py)
            if c is None or c == boundary_color or c == fill_color:
                continue
            self.set_pixel(px, py, fill_color)
            stack.extend([(px + 1, py), (px - 1, py), (px, py + 1), (px, py - 1)])


# ==========================================================================
#  2. COORDINATE MAPPING  --  world  ->  NDC  ->  device (viewport)
# ==========================================================================
class CoordinateMapper:
    """
    Two-dimensional viewing transformation.

        World window   : (xw_min, xw_max, yw_min, yw_max)   real numbers
        Viewport       : (xv_min, xv_max, yv_min, yv_max)   device pixels

    Window-to-viewport transformation:

        sx = (xv_max - xv_min) / (xw_max - xw_min)
        sy = (yv_max - yv_min) / (yw_max - yw_min)

        xv = xv_min + (xw - xw_min) * sx
        yv = yv_min + (yw - yw_min) * sy

    Changing the window = zoom / pan.  Changing the viewport = where on the
    screen the picture lands.
    """

    def __init__(self, window, viewport):
        self.set_window(*window)
        self.set_viewport(*viewport)

    def set_window(self, xw_min, xw_max, yw_min, yw_max):
        self.xw_min, self.xw_max = xw_min, xw_max
        self.yw_min, self.yw_max = yw_min, yw_max

    def set_viewport(self, xv_min, xv_max, yv_min, yv_max):
        self.xv_min, self.xv_max = xv_min, xv_max
        self.yv_min, self.yv_max = yv_min, yv_max

    # ---- scaling factors ----
    @property
    def sx(self):
        return (self.xv_max - self.xv_min) / (self.xw_max - self.xw_min)

    @property
    def sy(self):
        return (self.yv_max - self.yv_min) / (self.yw_max - self.yw_min)

    # ---- world -> normalized device coordinates (0..1) ----
    def world_to_ndc(self, xw, yw):
        nx = (xw - self.xw_min) / (self.xw_max - self.xw_min)
        ny = (yw - self.yw_min) / (self.yw_max - self.yw_min)
        return nx, ny

    # ---- world -> device pixel ----
    def world_to_device(self, xw, yw):
        xv = self.xv_min + (xw - self.xw_min) * self.sx
        yv = self.yv_min + (yw - self.yw_min) * self.sy
        return int(round(xv)), int(round(yv))

    # ---- inverse mapping : device pixel -> world (used for mouse picking) ----
    def device_to_world(self, xv, yv):
        xw = self.xw_min + (xv - self.xv_min) / self.sx
        yw = self.yw_min + (yv - self.yv_min) / self.sy
        return xw, yw

    def map_points(self, pts):
        return [self.world_to_device(x, y) for x in [0] for y in [0]] if not pts \
            else [self.world_to_device(x, y) for x, y in pts]

    def mapping_table(self, pts):
        """Returns rows of (world, ndc, device) -- paste this into the report."""
        rows = []
        for xw, yw in pts:
            nx, ny = self.world_to_ndc(xw, yw)
            xv, yv = self.world_to_device(xw, yw)
            rows.append(((xw, yw), (round(nx, 3), round(ny, 3)), (xv, yv)))
        return rows


# ==========================================================================
#  3. VISUALISATION HELPERS
# ==========================================================================
def show_raster(grid, title, filename, gridlines=True, label_pixels=False,
                highlight=None):
    """
    Renders the frame buffer with visible pixel boundaries so that the
    'raster' nature (discrete pixels, staircase effect) is clearly visible.
    """
    fig, ax = plt.subplots(figsize=(9, 9 * grid.height / grid.width + 0.8))
    ax.imshow(grid.buffer, interpolation="nearest",
              extent=(0, grid.width, 0, grid.height), origin="upper")

    if gridlines and grid.width <= 80:
        for x in range(grid.width + 1):
            ax.axvline(x, color="#3a3a3a", lw=0.5)
        for y in range(grid.height + 1):
            ax.axhline(y, color="#3a3a3a", lw=0.5)

    if label_pixels and grid.width <= 20:
        for y in range(grid.height):
            for x in range(grid.width):
                lit = grid.get_pixel(x, y) != grid.bg
                ax.text(x + 0.5, y + 0.5, f"{x},{y}", ha="center", va="center",
                        fontsize=6.5, color="black" if lit else "#7a7a7a")

    if highlight:
        for (hx, hy) in highlight:
            ax.add_patch(Rectangle((hx, hy), 1, 1, fill=False,
                                   edgecolor="#f39c12", lw=2))

    step = max(1, grid.width // 16)
    ax.set_xticks(range(0, grid.width + 1, step))
    ax.set_yticks(range(0, grid.height + 1, max(1, grid.height // 12)))
    ax.set_xlabel("X (column / device coordinate)")
    ax.set_ylabel("Y (row / device coordinate)")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_aspect("equal")
    plt.tight_layout()
    plt.savefig(filename, dpi=130, facecolor="white")
    plt.show()
    plt.close(fig)
    print(f"   [saved] {filename}")


def banner(text):
    print("\n" + "=" * 74)
    print(f" {text}")
    print("=" * 74)


# ==========================================================================
#  DEMO 1 : PIXEL GRID GENERATION + ADDRESSING
# ==========================================================================
def demo1_pixel_grid():
    banner("DEMO 1 : RASTER PIXEL GRID GENERATION AND PIXEL ADDRESSING")
    g = RasterGrid(16, 12, bg=WHITE)

    # individually addressed pixels
    for x, y, c in [(0, 0, RED), (15, 0, GREEN), (0, 11, BLUE), (15, 11, YELLOW),
                    (8, 6, MAGENTA)]:
        g.set_pixel(x, y, c)
        print(f"   set_pixel({x:2d},{y:2d}) -> memory row {g.height-1-y:2d}, col {x:2d}")

    g.draw_line_bresenham(2, 2, 13, 9, CYAN)      # staircase effect visible

    info = g.memory_report()
    print("\n   Frame buffer report")
    for k, v in info.items():
        print(f"     {k:<20}: {v}")

    show_raster(g, "Demo 1  |  16x12 Pixel Grid : addressing + staircase effect",
                "out1_pixel_grid.png", label_pixels=True,
                highlight=[(0, 0), (8, 6)])
    return g


# ==========================================================================
#  DEMO 2 : WINDOW TO VIEWPORT COORDINATE MAPPING
# ==========================================================================
def demo2_coordinate_mapping():
    banner("DEMO 2 : WORLD -> NDC -> DEVICE COORDINATE MAPPING")
    g = RasterGrid(120, 90, bg=(18, 18, 24))

    # A house shape defined in WORLD coordinates (real numbers, not pixels)
    house = [(-4, -3), (4, -3), (4, 2), (0, 5), (-4, 2)]
    door  = [(-1, -3), (1, -3), (1, 0), (-1, 0)]

    # ---- Viewport A : left half of the screen ----
    m1 = CoordinateMapper(window=(-6, 6, -5, 6), viewport=(4, 56, 5, 84))
    # ---- Viewport B : right half, different window (zoomed in) ----
    m2 = CoordinateMapper(window=(-2, 5, -3.5, 4), viewport=(64, 116, 5, 84))

    for mapper, col, dcol, name in ((m1, GREEN, YELLOW, "A"), (m2, BLUE, RED, "B")):
        # viewport border
        g.draw_polygon([(mapper.xv_min, mapper.yv_min), (mapper.xv_max, mapper.yv_min),
                        (mapper.xv_max, mapper.yv_max), (mapper.xv_min, mapper.yv_max)],
                       GREY)
        # everything drawn now is clipped to this viewport (scissoring)
        g.set_clip(mapper.xv_min + 1, mapper.xv_max - 1,
                   mapper.yv_min + 1, mapper.yv_max - 1)
        dev_house = [mapper.world_to_device(x, y) for x, y in house]
        dev_door  = [mapper.world_to_device(x, y) for x, y in door]
        g.draw_polygon(dev_house, col)
        g.fill_polygon_scanline(dev_door, dcol)
        clipped = g.clipped_out
        g.clear_clip()

        print(f"\n   Viewport {name}: window={mapper.xw_min},{mapper.xw_max},"
              f"{mapper.yw_min},{mapper.yw_max}  sx={mapper.sx:.3f}  sy={mapper.sy:.3f}"
              f"  (pixels clipped away: {clipped})")
        print("     world (xw,yw)   ->     NDC (nx,ny)     ->  device (xv,yv)")
        for w, n, d in mapper.mapping_table(house):
            print(f"     {str(w):<16} -> {str(n):<20} -> {d}")

    # inverse mapping check
    xv, yv = 30, 40
    xw, yw = m1.device_to_world(xv, yv)
    print(f"\n   Inverse map (picking): device({xv},{yv}) -> world"
          f"({xw:.2f},{yw:.2f})  ->  back to device{m1.world_to_device(xw, yw)}")

    show_raster(g, "Demo 2  |  Same object, two windows/viewports (zoom via window)",
                "out2_coordinate_mapping.png", gridlines=False)
    return g


# ==========================================================================
#  DEMO 3 : DDA vs BRESENHAM  +  MIDPOINT CIRCLE
# ==========================================================================
def demo3_algorithms():
    banner("DEMO 3 : SCAN CONVERSION -- DDA vs BRESENHAM vs MIDPOINT CIRCLE")
    g = RasterGrid(60, 45, bg=(18, 18, 24))

    p_dda = g.draw_line_dda(2, 2, 28, 20, RED)
    p_bre = g.draw_line_bresenham(2, 6, 28, 24, GREEN)
    # the two lines are identical except for a +4 vertical offset, so any
    # mismatch after removing that offset is a real algorithmic difference
    diff = sum(1 for a, b in zip(p_dda, p_bre) if a != (b[0], b[1] - 4))
    print(f"   DDA plotted {len(p_dda)} pixels, Bresenham plotted {len(p_bre)} pixels")
    print(f"   pixel-position differences between the two: {diff}")

    g.draw_circle_midpoint(43, 30, 12, CYAN)
    g.draw_circle_midpoint(43, 30, 5, YELLOW)
    tri = [(34, 3), (56, 3), (45, 15)]
    g.fill_polygon_scanline(tri, MAGENTA)
    g.draw_polygon(tri, WHITE)
    print(f"   total raster write operations: {g.pixel_writes}")

    show_raster(g, "Demo 3  |  DDA (red) / Bresenham (green) / Midpoint circle / fill",
                "out3_algorithms.png")
    return g


# ==========================================================================
#  DEMO 4 : RESOLUTION COMPARISON (why raster images pixelate)
# ==========================================================================
def demo4_resolution():
    banner("DEMO 4 : EFFECT OF RESOLUTION ON RASTER REPRESENTATION")
    resolutions = [(20, 20), (40, 40), (80, 80), (160, 160)]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))

    for ax, (w, h) in zip(axes, resolutions):
        g = RasterGrid(w, h, bg=(18, 18, 24))
        m = CoordinateMapper(window=(-1.2, 1.2, -1.2, 1.2),
                             viewport=(0, w - 1, 0, h - 1))
        # circle + diagonal defined in world space, rasterised at this resolution
        pts = [m.world_to_device(np.cos(t), np.sin(t))
               for t in np.linspace(0, 2 * np.pi, 720)]
        for x, y in pts:
            g.set_pixel(x, y, CYAN)
        a = m.world_to_device(-0.85, -0.85)
        b = m.world_to_device(0.85, 0.85)
        g.draw_line_bresenham(*a, *b, YELLOW)

        info = g.memory_report()
        ax.imshow(g.buffer, interpolation="nearest", origin="upper")
        ax.set_title(f"{w}x{h}\n{info['total_pixels']} px | "
                     f"{info['buffer_size_KB']} KB", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
        print(f"   {w:3d}x{h:<3d} -> {info['total_pixels']:6d} pixels, "
              f"{info['buffer_size_KB']:8.2f} KB frame buffer")

    fig.suptitle("Demo 4  |  Same world-space object rasterised at four resolutions",
                 fontweight="bold", y=0.99)
    plt.tight_layout(rect=(0, 0, 1, 0.93))
    plt.savefig("out4_resolution.png", dpi=130, facecolor="white")
    plt.show()
    plt.close(fig)
    print("   [saved] out4_resolution.png")


def demo5_function_plot():
    banner("DEMO 5 : PLOTTING y = sin(x) USING THE COORDINATE MAPPER")
    g = RasterGrid(140, 70, bg=(18, 18, 24))
    m = CoordinateMapper(window=(0, 4 * np.pi, -1.5, 1.5),
                         viewport=(6, 133, 4, 65))

    # axes drawn by mapping world y=0 and x=0 lines
    x0, y0 = m.world_to_device(0, 0)
    x1, _ = m.world_to_device(4 * np.pi, 0)
    g.draw_line_bresenham(x0, y0, x1, y0, GREY)

    prev = None
    for xw in np.linspace(0, 4 * np.pi, 600):
        cur = m.world_to_device(xw, np.sin(xw))
        if prev:
            g.draw_line_bresenham(*prev, *cur, GREEN)     
        prev = cur

    prev = None
    for xw in np.linspace(0, 4 * np.pi, 600):
        cur = m.world_to_device(xw, np.cos(xw) * 0.6)
        if prev:
            g.draw_line_bresenham(*prev, *cur, MAGENTA)
        prev = cur

    print(f"   window = (0, 4pi) x (-1.5, 1.5)   viewport = "
          f"({m.xv_min},{m.xv_max}) x ({m.yv_min},{m.yv_max})")
    print(f"   sx = {m.sx:.4f} px per world unit,  sy = {m.sy:.4f} px per world unit")
    print(f"   pixels written = {g.pixel_writes}")

    show_raster(g, "Demo 5  |  sin(x) [green] and 0.6cos(x) [purple] via window-viewport map",
                "out5_function_plot.png", gridlines=False)


# ==========================================================================
#  MAIN
# ==========================================================================
DEMOS = {1: demo1_pixel_grid, 2: demo2_coordinate_mapping, 3: demo3_algorithms,
         4: demo4_resolution, 5: demo5_function_plot}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Raster Pixel Grid & Coordinate Mapping")
    ap.add_argument("--demo", type=int, choices=list(DEMOS), default=0,
                    help="run one demo (1-5); default runs all")
    args = ap.parse_args()

    print("RASTER PIXEL GRID GENERATION AND COORDINATE MAPPING SYSTEM")
    print("Arya Utkarsh | 2411021060543 | Computer Graphics | Raster Graphics")

    if args.demo:
        DEMOS[args.demo]()
    else:
        for fn in DEMOS.values():
            fn()

    banner("ALL DEMONSTRATIONS COMPLETED -- output screenshots saved as out*.png")