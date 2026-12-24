"""ParaView rendering of the thermal time series (blueprint section 11).

    pvbatch --force-offscreen-rendering viz/paraview_thermal.py [--frames N] [--width W --height H]

Reads outputs/export/thermal.pvd (see viz/export_vtk_hdf5.py) and
writes outputs/render/paraview/frame_%05d.png.
"""
import argparse
import os

from paraview.simple import (ColorBy, GetActiveViewOrCreate, GetColorTransferFunction, GetScalarBar, PVDReader,
                             Render, ResetCamera, SaveScreenshot, Show)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frames", type=int, default=0, help="0 = all time steps")
    ap.add_argument("--width", type=int, default=3840)
    ap.add_argument("--height", type=int, default=2160)
    ap.add_argument("--tmin", type=float, default=150.0)
    ap.add_argument("--tmax", type=float, default=380.0)
    args = ap.parse_args()

    reader = PVDReader(FileName=os.path.join(ROOT, "outputs", "export", "thermal.pvd"))
    reader.UpdatePipeline()
    view = GetActiveViewOrCreate("RenderView")
    view.ViewSize = [args.width, args.height]
    view.UseColorPaletteForBackground = 0
    view.Background = [0.04, 0.06, 0.11]
    view.OrientationAxesVisibility = 0

    display = Show(reader, view)
    ColorBy(display, ("CELLS", "temperature_K"))
    lut = GetColorTransferFunction("temperature_K")
    lut.ApplyPreset("Inferno (matplotlib)", True)
    lut.RescaleTransferFunction(args.tmin, args.tmax)
    display.SetScalarBarVisibility(view, True)
    bar = GetScalarBar(lut, view)
    bar.Title, bar.ComponentTitle = "surface temperature (K)", ""
    bar.WindowLocation = "Any Location"
    bar.Position, bar.ScalarBarLength = [0.90, 0.2], 0.6
    display.Ambient, display.Diffuse = 0.75, 0.25

    ResetCamera(view)
    camera = view.GetActiveCamera()
    camera.Azimuth(40)
    camera.Elevation(20)
    camera.Dolly(1.15)

    out = os.path.join(ROOT, "outputs", "render", "paraview")
    os.makedirs(out, exist_ok=True)
    times = list(reader.TimestepValues)
    if args.frames:
        step = max(1, len(times) // args.frames)
        times = times[::step][:args.frames]
    for i, t in enumerate(times):
        view.ViewTime = t
        Render(view)
        SaveScreenshot(os.path.join(out, "frame_%05d.png" % i), view, ImageResolution=[args.width, args.height])
    print("%d frames -> %s" % (len(times), out))


if __name__ == "__main__":
    main()
