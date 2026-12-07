# Astral Plane

Astral Plane is a real-time RGB-D visual SLAM application for the first-generation Microsoft Kinect. It captures color and registered depth frames with libfreenect, tracks the camera pose with ORB-SLAM3, and visualizes the results in a desktop interface.

| SLAM State | Depth |
| --- | --- |
| ![SLAM State view](docs/images/slam-state.png) | ![Depth view](docs/images/depth.png) |

| Trajectory | Point Cloud |
| --- | --- |
| ![Trajectory view](docs/images/trajectory.png) | ![Point Cloud view](docs/images/point-cloud.png) |

## Views

Switch views with the on-screen buttons or keys `1`–`4`:

1. **SLAM State** — the live color image with detected corners highlighted. These markers are computed for display and are not the features tracked by ORB-SLAM3.
2. **Depth** — a colorized view of the Kinect depth image.
3. **Trajectory** — the camera path estimated from tracked frames.
4. **Point Cloud** — a colored 3D map accumulated from depth frames. Drag to orbit and scroll to zoom. Click **Export** to save the current map as a timestamped PLY file in `exports/` under the working directory.

## Requirements

- A connected and powered Kinect v1.
- A compatible Python version and [`uv`](https://docs.astral.sh/uv/).
- The native `libfreenect`, `libusb`, and SDL libraries required by Pygame, with USB access to the Kinect.

## Run

```sh
uv sync
uv run python -m astral_plane
```

The Kinect calibration and ORB-SLAM3 settings are in `assets/KinectV1.yaml`. The ORB-SLAM3 vocabulary archive is in `assets/ORBvoc.txt.tar.gz` and is extracted to the user cache on first run.

Press `Esc` or close the window to exit.

## View an exported point cloud

```sh
make view exports/point_cloud_example.ply
```

Drag with the left mouse button to rotate, scroll to zoom, and press `Esc` to exit.
