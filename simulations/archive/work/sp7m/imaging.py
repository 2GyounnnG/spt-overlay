"""C++ camera bindings, movie calibration, and checks on image formation."""
import csv
import ctypes as ct
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import subprocess
import time
from uuid import uuid4

import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.special import erf, ndtri
import tifffile

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
PIXEL = .1295
RNG_SEED = 910582321
P, I, D, F, U = ct.c_void_p, ct.c_int, ct.c_double, ct.c_float, ct.c_uint64
LIB = ct.CDLL(str(ROOT / "lib/image.dylib"))
NORMAL = ndtri((np.arange(65536) + .5)/65536).astype(np.float32)

for name, args, result in (
    ("camera_new", [I, I, D, F, F, F, P], P),
    ("camera_free", [P], None),
    ("camera_render", [P, P, P, I, I, U, U, P], None),
    ("camera_detect", [P, P, P, I], I),
    ("camera_isolated", [P, P, P, P, P, P, I, I, U, U, P, P, I, P, P], I),
    ("render_exact", [P, P, I, I, D, D, P], None),
):
    function = getattr(LIB, name)
    function.argtypes = args
    function.restype = result


def power_check():
    if "AC Power" not in subprocess.check_output(["pmset", "-g", "ps"], text=True).splitlines()[0]:
        raise SystemExit("Paused: AC power required.")
    load = subprocess.check_output(["sysctl", "-n", "vm.loadavg"], text=True)
    if float(load.split()[1]) > 12:
        raise SystemExit(f"Paused: current load {load.strip()}.")


def ptr(array):
    assert array.flags.c_contiguous
    return array.ctypes.data


class Camera:
    def __init__(self, width, height, sigma, background, noise, gain_adu):
        self.handle = LIB.camera_new(width, height, sigma, background, noise, gain_adu, ptr(NORMAL))
        self.shape = (height, width)
        self.output = np.empty((width*height, 4))
        self.render_cpu = self.detect_cpu = 0.
        self.isolated_cpu = 0.

    def __enter__(self):
        return self

    def __exit__(self, *_):
        LIB.camera_free(self.handle)

    def image(self):
        return np.empty(self.shape, np.float32)

    def render(self, paths, flux, seed, frame, image):
        t = time.process_time()
        LIB.camera_render(self.handle, ptr(paths), ptr(flux), len(paths), paths.shape[1],
                          seed, frame, ptr(image))
        self.render_cpu += time.process_time()-t

    def detect(self, image):
        t = time.process_time()
        n = LIB.camera_detect(self.handle, ptr(image), ptr(self.output), len(self.output))
        self.detect_cpu += time.process_time()-t
        if n < 0:
            raise ValueError("Detector output exceeds capacity")
        return self.output[:n].copy()

    def isolated(self, paths, flux, ids, seed, frame, image):
        started = time.process_time()
        centers = paths.mean(axis=1)
        translated = paths-centers[:, None, :]+image.shape[0]*PIXEL/2
        shifts = np.rint((translated[:, 0]-paths[:, 0])/PIXEL)*PIXEL
        moved = paths+shifts[:, None, :]
        output = np.empty((len(paths), 4))
        selected = np.empty(len(paths), np.int32)
        n = LIB.camera_isolated(self.handle, ptr(moved), ptr(flux), ptr(shifts), ptr(centers), ptr(ids),
                                len(paths), paths.shape[1], seed, frame, ptr(image),
                                ptr(self.output), len(self.output), ptr(output), ptr(selected))
        self.isolated_cpu += time.process_time()-started
        if n < 0:
            raise ValueError("Isolated detector output exceeds capacity")
        return output[:n], selected[:n]


def render_fixture():
    data = np.loadtxt(ROOT / "render_test.csv", skiprows=1, delimiter=",")
    xy, photons = [np.ascontiguousarray(a) for a in (data[:, :2], data[:, 2])]
    image = np.empty((32, 32))
    LIB.render_exact(ptr(xy), ptr(photons), len(data), 32, .13, 10., ptr(image))
    edge = np.arange(33)*PIXEL
    wx = np.diff(erf((edge[None, :]-xy[:, [0]])/(.13*np.sqrt(2))), axis=1)/2
    wy = np.diff(erf((edge[None, :]-xy[:, [1]])/(.13*np.sqrt(2))), axis=1)/2
    expected = 10 + np.einsum("ni,nj,n->ij", wy, wx, photons)
    np.savez_compressed(ROOT / "render_test.npz", image=image)
    return float(np.max(np.abs(expected-image)/expected))


def assign(a, b, radius):
    """One-to-one matches, maximizing cardinality before minimizing distance."""
    if len(a) == 0 or len(b) == 0:
        return np.empty((0, 2), dtype=np.int64), np.empty(0)
    distances = np.linalg.norm(a[:, None]-b, axis=2)
    rows, cols = linear_sum_assignment(np.where(distances <= radius, distances,
                                                 radius*(len(a)+len(b)+1)))
    d = distances[rows, cols]
    keep = d <= radius
    return np.column_stack((rows[keep], cols[keep])), d[keep]


def setup_real():
    base = PROJECT / "work/sp1d/data/DATA.zip"
    with ZipFile(base) as archive:
        movie = BytesIO(archive.read("DATA/Movies/PBP1b/Example_movie_PBP1b_G0.tif"))
        with archive.open("DATA/Tracks/PBP1b/G0-Replicate1/AV130_F_488_20ms_1.csv") as table:
            rows = list(csv.DictReader(line.decode() for line in table))
    points = np.array([(int(r["FRAME"]), float(r["POSITION_X"]), float(r["POSITION_Y"]),
                        float(r["QUALITY"]), int(r["VISIBILITY"])) for r in rows])
    points = points[np.argsort(points[:, 0], kind="stable")]
    return tifffile.TiffFile(movie), points


def camera_parameters(tiff, points):
    sample = np.arange(60, len(tiff.pages)-1, 17)
    a = np.stack([tiff.pages[i].asarray() for i in sample]).astype(np.float32)
    b = np.stack([tiff.pages[i+1].asarray() for i in sample]).astype(np.float32)
    baseline = np.median(a, axis=0)
    limits = np.quantile(baseline, [.1, .5, .9])
    keep = (baseline >= limits[0]) & (baseline <= limits[2])
    # Robust temporal noise avoids bright spots and slowly varying image structure.
    noise = np.median(np.abs(a[:, keep]-b[:, keep]))/(.67449*np.sqrt(2))
    gain = []
    for level in np.arange(limits[0], limits[2]+1):
        mask = baseline == level
        if np.count_nonzero(mask) < 1000:
            continue
        delta = (a[:, mask]-b[:, mask])/np.sqrt(2)
        clipped = delta[np.abs(delta) < 4*noise]
        gain.append((float(level), float(np.mean(clipped**2))))
    gain_adu = max(0., float(np.polyfit(*np.array(gain).T, 1)[0]))
    offset = np.arange(-4, 5)
    fits = []
    for frame, image in zip(sample[::2], a[::2]):
        p = points[(points[:, 0] == frame) & (points[:, 4] == 1)]
        if len(p) < 2:
            continue
        isolated = cKDTree(p[:, 1:3]).query(p[:, 1:3], k=2)[0][:, 1] > 1.25
        for _, x, y, quality, _ in p[isolated & (p[:, 3] >= 25)][:24]:
            ix, iy = np.rint(np.array([x, y])/PIXEL).astype(int)
            if not (4 <= ix < image.shape[1]-4 and 4 <= iy < image.shape[0]-4):
                continue
            cut = image[iy+offset[:, None], ix+offset].astype(float)

            def residual(q):
                sx, sy, u, v, flux, bg = q
                wx = np.diff(erf((np.arange(-4.5, 5)-u)/(sx*np.sqrt(2))))/2
                wy = np.diff(erf((np.arange(-4.5, 5)-v)/(sy*np.sqrt(2))))/2
                return (flux*wy[:, None]*wx+bg-cut).ravel()

            fit = least_squares(residual, [1., 1., 0., 0., quality*12, np.median(cut)],
                                bounds=([.4,.4,-1.,-1.,0.,0.], [3.,3.,1.,1.,5000.,200.]))
            if fit.success:
                fits.append([*fit.x, quality])
    estimates = np.array(fits)
    sigma_axes = PIXEL*np.median(estimates[:, :2], axis=0)
    return dict(sigma=float(np.sqrt(np.prod(sigma_axes))), sigma_x=float(sigma_axes[0]),
                sigma_y=float(sigma_axes[1]), background=float(limits[1]), noise=float(noise),
                gain_adu=gain_adu, field_bg_p10=float(limits[0]), field_bg_p90=float(limits[2]),
                measured_spots=len(fits), flux_percentiles=np.quantile(estimates[:, 4], [.1,.5,.9]).tolist(),
                photon_transfer=gain, sample_frames=len(sample))


def real_compare(tiff, points, config, start, end):
    w, h = tiff.pages[0].shape[::-1]
    groups = {}
    with camera_for(w, h, config) as camera:
        for frame in range(start, end):
            if frame % 50 == 0:
                power_check()
            reference = points[points[:, 0] == frame]
            # TrackMate assigns physical x=0 to the center of its first pixel.
            local = camera.detect(tiff.pages[frame].asarray().astype(np.float32))
            our_xy = local[:, :2]-PIXEL/2
            groups[frame] = {}
            for label, mask in (("visible", reference[:, 4] == 1), ("all_csv", np.ones(len(reference), bool))):
                selected = reference[mask]
                for radius in (PIXEL, 2*PIXEL):
                    matches, dist = assign(selected[:, 1:3], our_xy, radius)
                    groups[frame][f"{label}_{radius:g}"] = dict(
                        ref=len(selected), ours=len(local), distances_um=dist.tolist(),
                        quality_delta=(local[matches[:, 1], 3]-selected[matches[:, 0], 3]).tolist())
    return groups


def isolated(config, flux, n=2000, motion=False):
    rng = np.random.default_rng(RNG_SEED+int(motion))
    offset = rng.uniform(7, 8, (n, 1, 2))*PIXEL
    paths = offset
    if motion:
        increments = rng.normal(0, np.sqrt(2*.10658*.015/5), (n, 5, 2))
        paths = offset+np.cumsum(increments, axis=1)
    centers = paths.mean(axis=1)
    distances, displacement, detected_center_displacement = [], [], []
    with camera_for(15, 15, config) as camera:
        image = camera.image()
        for i, path in enumerate(paths):
            camera.render(path[None], np.asarray([float(flux[i] if np.ndim(flux) else flux)]),
                          RNG_SEED, i, image)
            found = camera.detect(image)
            delta = found[:, :2]-centers[i]
            d = np.linalg.norm(delta, axis=1)
            if len(d) and d.min() <= 2*PIXEL:
                j = np.argmin(d)
                distances.append(d[j])
                displacement.append(delta[j])
                detected_center_displacement.append(found[j, :2]-offset[i, 0])
    distances = np.array(distances)
    return dict(n=n, found=len(distances), detection_rate=len(distances)/n,
                rms_axis_um=float(np.sqrt(np.mean(distances**2)/2)) if len(distances) else None,
                mean_xy_error_um=np.mean(displacement, axis=0).tolist() if len(distances) else None,
                initial_displacement_rms_axis_um=(
                    float(np.sqrt(np.mean(np.array(detected_center_displacement)**2))) if len(distances) else None))


def fisher_limit(config, flux):
    grid = np.arange(-7, 9)*PIXEL
    sigma = config["sigma"]
    w = np.diff(erf(grid/(sigma*np.sqrt(2))))/2
    dw = -np.diff(np.exp(-(grid/sigma)**2/2))/(np.sqrt(2*np.pi)*sigma)
    mean = flux*np.outer(w, w)
    gradient = flux*np.outer(w, dw)
    gain = config["gain_adu"]
    variance = config["noise"]**2 + gain*mean
    return float(1/np.sqrt(np.sum(gradient**2/variance + .5*(gain*gradient/variance)**2)))


def calibrate_flux(config):
    lo, hi = 100., 1600.
    history = []
    for _ in range(12):
        mid = (lo+hi)/2
        result = isolated(config, mid, 1500)
        error = result["rms_axis_um"]
        history.append(dict(flux=mid, **result))
        if error is None or error > .019:
            lo = mid
        else:
            hi = mid
    return min((r for r in history if r["rms_axis_um"] is not None),
               key=lambda r: abs(r["rms_axis_um"]-.019))["flux"], history


def camera_for(width, height, config):
    return Camera(width, height, **{key: config[key]
                                  for key in ("sigma", "background", "noise", "gain_adu")})


def write_json(path, data):
    temporary = path.with_suffix(f".{uuid4().hex}.partial")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def write_npz(path, **arrays):
    temporary = path.with_suffix(f".{uuid4().hex}.partial")
    with temporary.open("xb") as stream:
        with ZipFile(stream, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
            for key, data in arrays.items():
                with archive.open(key+".npy", "w", force_zip64=True) as member:
                    np.lib.format.write_array(member, np.asanyarray(data), allow_pickle=False)
    temporary.replace(path)


def calibration_and_movie():
    power_check()
    target = ROOT / "movie_check"
    target.mkdir(exist_ok=True)
    config_path = ROOT / "camera.json"
    tiff, points = setup_real()
    with tiff:
        config = camera_parameters(tiff, points)
        config["flux"], history = calibrate_flux(config)
        config["fixture_max_relative_difference"] = render_fixture()
        write_json(config_path, config)
        write_json(ROOT / "brightness_calibration.json", history)
        for start in range(0, len(tiff.pages), 50):
            power_check()
            checkpoint = target / f"frames_{start:04d}.json"
            if checkpoint.exists():
                continue
            out = real_compare(tiff, points, config, start, min(start+50,len(tiff.pages)))
            write_json(checkpoint, out)
            print(f"TIFF frames {start}–{start+len(out)-1}", flush=True)


if __name__ == "__main__":
    calibration_and_movie()
